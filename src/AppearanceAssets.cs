using System.IO.Compression;
using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;

namespace Aetherform;

internal sealed class AppearanceManifest
{
    public int Schema { get; set; }
    public string Shader { get; set; } = "";
    public string ShaderSourceHash { get; set; } = "";
    public uint Sampler { get; set; }
    public uint[] Parameters { get; set; } = [];
    public uint[] PaletteSamplers { get; set; } = [];
    public int PatchedVariants { get; set; } = 192;
    public string[] MaterialCandidates { get; set; } = [];
    public Dictionary<string,string> MaterialLayouts { get; set; } = [];
    public List<OverlayDefinition> Overlays { get; set; } = [];
    public Dictionary<string, string> CleanDiffuse { get; set; } = [];
    public Dictionary<string, string> CleanMaterialHashes { get; set; } = [];
    public Dictionary<string, string> MaterialTemplates { get; set; } = [];
    public Dictionary<string, string> Tails { get; set; } = [];
    public Dictionary<string, string> ReplacementEars { get; set; } = [];
    public Dictionary<string, string> HighlightTips { get; set; } = [];
    public Dictionary<string, ModelRecipe> Models { get; set; } = [];
    public Dictionary<string, string> Hashes { get; set; } = [];
    internal string[] OverlayMaterials => Overlays.SelectMany(d=>d.Masks.Keys).Concat(MaterialCandidates).Distinct().ToArray();
}

internal sealed class ModelRecipe
{
    public string SourceHash { get; set; } = "";
    public string ResultHash { get; set; } = "";
    public string Patch { get; set; } = "";
    public string EarlessHash { get; set; } = "";
    public int[][] HiddenEarRanges { get; set; } = [];
    public string ScalpPatch { get; set; } = "";
    public string ScalpHash { get; set; } = "";
}

internal sealed class AppearanceAssets
{
    internal AppearanceManifest Manifest { get; }
    internal string Root { get; }
    private readonly string cache;

    // The foreground wardrobe request and background generation share this cache.
    // Publish complete files in one rename; never truncate a path Penumbra can read.
    internal static void EnsureFile(string path, byte[] bytes, string expectedHash) => EnsureFile(path, () => bytes, expectedHash);
    private static void EnsureFile(string path, Func<byte[]> create, string expectedHash)
        => Aether.IO.AtomicFile.Ensure(path,create,expectedHash);
    private readonly System.Collections.Concurrent.ConcurrentDictionary<string,Lazy<string>> textures=new();
    private string CachedTexture(string key,Func<byte[]> create)
    {
        var value=textures.GetOrAdd(key,_=>new(()=>Store(create(),".tex")));
        try { return value.Value; }
        catch
        {
            // Lazy retains exceptions: a temporary lock must not poison all future retries.
            ((ICollection<KeyValuePair<string,Lazy<string>>>)textures).Remove(new(key,value));
            throw;
        }
    }
    internal AppearanceAssets(string archive, string directory, CancellationToken cancellation=default)
    {
        string hash = Hash(File.ReadAllBytes(archive));
        Root = Path.Combine(directory, "assets", hash); cache = Path.Combine(directory, "generated");
        using var zip = ZipFile.OpenRead(archive);
        Manifest = JsonSerializer.Deserialize<AppearanceManifest>(zip.GetEntry("appearance.json")!.Open())!;
        if (Manifest.Schema != 1 || Manifest.Parameters.Length != 4 || Manifest.PaletteSamplers.Length is not (0 or 4)) throw new InvalidDataException("Unsupported appearance catalogue.");
        foreach(var definition in Manifest.Overlays.Where(d=>d.SharedPalette.Length>0))
        {
            var palette=Manifest.Overlays.Single(d=>d.Id==definition.SharedPalette&&d.SharedPalette.Length==0);
            definition.Colors=new(palette.Colors);definition.ColorChannels=[..palette.ColorChannels];definition.CustomDefaults=[..palette.CustomDefaults];
        }
        Directory.CreateDirectory(Root); Directory.CreateDirectory(cache);
        foreach (var (relative, expected) in Manifest.Hashes)
        {
            cancellation.ThrowIfCancellationRequested();
            string path = SafePath(Root, relative);
            EnsureFile(path, () =>
            {
                var entry = zip.GetEntry(relative) ?? throw new InvalidDataException("Missing appearance asset: " + relative);
                using var input = entry.Open(); using var bytes = new MemoryStream(); input.CopyTo(bytes);
                return bytes.ToArray();
            }, expected);
        }
    }
    internal static string Hash(byte[] bytes) => Convert.ToHexStringLower(SHA256.HashData(bytes));
    internal static string SafePath(string root, string relative)
    {
        string path = Path.GetFullPath(Path.Combine(root, relative.Replace('\\', '/')));
        if (!path.StartsWith(Path.GetFullPath(root) + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Appearance asset escapes its directory.");
        return path;
    }
    internal string Asset(string relative)
    {
        if (!Manifest.Hashes.ContainsKey(relative)) throw new InvalidDataException("Unregistered appearance asset: " + relative);
        return SafePath(Root, relative);
    }
    internal string Store(byte[] bytes, string extension)
    {
        string hash=Hash(bytes),path = Path.Combine(cache, hash + extension);
        EnsureFile(path, bytes, hash);
        return path;
    }
    internal Dictionary<string, string> Files(Dictionary<string, string> files) => files.ToDictionary(p => p.Key, p => Asset(p.Value));

    // Recipes contain copies from a verified original plus small literal insertions.
    // Original hair/face model files are read from the game, never shipped in this pack.
    internal string Generate(ModelRecipe recipe, byte[] original)
    {
        if (Hash(original) != recipe.SourceHash) throw new InvalidDataException("The game model changed; its Aetherform ear recipe needs updating.");
        string expected=recipe.ScalpHash.Length>0?recipe.ScalpHash:recipe.EarlessHash.Length>0?recipe.EarlessHash:recipe.ResultHash;
        string ready = Path.Combine(cache, expected + ".mdl");
        EnsureFile(ready, () =>
        {
            byte[] result=ApplyRecipe(original,File.ReadAllBytes(Asset(recipe.Patch)));
            if(Hash(result)!=recipe.ResultHash)throw new InvalidDataException("Ear recipe result failed verification.");
            result=HideEarTriangles(result,recipe.HiddenEarRanges);
            if(recipe.ScalpPatch.Length==0)return result;
            if(Hash(result)!=recipe.EarlessHash)throw new InvalidDataException("Scalp coverage source failed verification.");
            return ApplyRecipe(result,File.ReadAllBytes(Asset(recipe.ScalpPatch)));
        }, expected);
        return ready;
    }
    internal static byte[] HideEarTriangles(byte[] model,int[][] ranges)
    {
        // A full-mesh draw can bypass the per-part counts. Degenerate the native
        // ear indices too, without touching hair vertices or the added ears.
        int end=0;
        foreach(var range in ranges)
        {
            if(range.Length!=2||range[0]<end||range[0]%2!=0||range[1]<=0||range[1]%6!=0||range[0]>model.Length-range[1])
                throw new InvalidDataException("Invalid hidden ear triangle range.");
            model.AsSpan(range[0],range[1]).Clear();end=range[0]+range[1];
        }
        return model;
    }
    internal static byte[] ApplyRecipe(byte[] original, byte[] patch)
    {
        using var input = new BinaryReader(new MemoryStream(patch));
        if (input.ReadUInt32() != 0x31504641) throw new InvalidDataException("Invalid ear recipe."); // AFP1
        int size = input.ReadInt32();
        if (size < 0 || size > 64 * 1024 * 1024) throw new InvalidDataException("Oversized ear recipe.");
        using var output = new MemoryStream(size);
        while (output.Length < size)
        {
            byte kind = input.ReadByte(); int count = input.ReadInt32();
            if (count <= 0 || count > size - output.Length) throw new InvalidDataException("Invalid ear recipe length.");
            if (kind == 0)
            {
                int offset = input.ReadInt32();
                if (offset < 0 || offset > original.Length - count) throw new InvalidDataException("Invalid ear recipe copy.");
                output.Write(original, offset, count);
            }
            else if (kind == 1)
            {
                byte[] literal = input.ReadBytes(count); if (literal.Length != count) throw new InvalidDataException("Truncated ear recipe."); output.Write(literal);
            }
            else throw new InvalidDataException("Unknown ear recipe operation.");
        }
        if (input.BaseStream.Position != input.BaseStream.Length) throw new InvalidDataException("Trailing ear recipe data.");
        return output.ToArray();
    }

    internal void Validate(Dictionary<string, OverlayChoice> choices)
    {
        foreach (var (id, choice) in choices.Where(p => p.Value.Enabled))
        {
            var definition = Manifest.Overlays.SingleOrDefault(d => d.Id == id) ?? throw new InvalidDataException("Unknown overlay: " + id);
            if (definition.UsesShader(choice))
            {
                definition.ResolveColor(choice);
                if(choice.Color=="Custom")for(int i=1;i<definition.ColorChannels.Length;i++)definition.ResolveColor(new(){Color="Custom",Custom=definition.CustomColor(choice,i)});
            }
            else if (!definition.TextureOptions.ContainsKey(choice.Color)) throw new InvalidDataException("Unknown texture overlay preset: " + choice.Color);
        }
        foreach (string material in Manifest.Overlays.SelectMany(d => d.Masks.Keys).Distinct())
            if (Manifest.Overlays.Count(d => choices.GetValueOrDefault(d.Id) is { Enabled: true } c && d.UsesShader(c) && d.Masks.ContainsKey(material)) > 4)
                throw new InvalidDataException("Up to four shader overlays can share a material.");
        foreach(string diffuse in Manifest.Overlays.SelectMany(d=>d.DiffuseMasks.Keys).Distinct())
            if(Manifest.Overlays.Count(d=>choices.GetValueOrDefault(d.Id) is {Enabled:true} c&&d.UsesShader(c)&&d.DiffuseMasks.ContainsKey(diffuse))>4)
                throw new InvalidDataException("Up to four shader overlays can share a material.");
    }
    private string LegacyShaderFile()
    {
        using var resource=typeof(AppearanceAssets).Assembly.GetManifestResourceStream("Aetherform.LegacySkin")
            ??throw new InvalidDataException("Missing Legacy shader delta.");
        byte[] original=new byte[32],expected=new byte[32];
        resource.ReadExactly(original);resource.ReadExactly(expected);
        string hash=Convert.ToHexString(expected).ToLowerInvariant();
        string path=Path.Combine(cache,hash+".shpk");
        EnsureFile(path,()=>
        {
            var bytes=File.ReadAllBytes(Asset(Manifest.Shader));
            if(!SHA256.HashData(bytes).SequenceEqual(original))throw new InvalidDataException("Legacy shader source mismatch.");
            using var gzip=new GZipStream(resource,CompressionMode.Decompress);
            var block=new byte[8192];
            for(int i=0;i<bytes.Length;i+=block.Length)
            {
                int count=Math.Min(block.Length,bytes.Length-i);
                gzip.ReadExactly(block.AsSpan(0,count));
                for(int j=0;j<count;j++)bytes[i+j]^=block[j];
            }
            if(gzip.ReadByte()!=-1||!SHA256.HashData(bytes).SequenceEqual(expected))throw new InvalidDataException("Invalid Legacy shader.");
            return bytes;
        },hash);
        return path;
    }

    internal Dictionary<string,string> LegacyMaterials(IReadOnlyDictionary<string,string> files)
    {
        var result=new Dictionary<string,string>();
        if(!files.ContainsKey(AppearanceMaterial.ShaderPath))return result;
        foreach(var (game,path) in files)
        {
            if(!game.Contains("/obj/body/",StringComparison.OrdinalIgnoreCase)||
               !game.EndsWith(".mtrl",StringComparison.OrdinalIgnoreCase)||!Path.IsPathFullyQualified(path))continue;
            if(AppearanceMaterial.WithLegacyDecal(File.ReadAllBytes(path)) is {} marked)
                result[game]=Store(marked,".mtrl");
        }
        if(result.Count!=0)result[AppearanceMaterial.LegacyPath]=LegacyShaderFile();
        return result;
    }

    private readonly System.Collections.Concurrent.ConcurrentDictionary<string,(string Diffuse,string? Normal)> baked=new();

    internal Dictionary<string, string> Overlays(Dictionary<string, OverlayChoice> choices, Func<string, byte[]?> read,IEnumerable<string>? order=null,SkinLook? bake=null,CancellationToken token=default)
    {
        Validate(choices);
        var enabled = (order??[]).Concat(choices.Keys).Distinct().Where(id=>choices.GetValueOrDefault(id)?.Enabled==true)
            .Select(id=>Manifest.Overlays.Single(d=>d.Id==id)).ToArray();
        var files = new Dictionary<string, string>();
        foreach (var definition in enabled.Where(d => !d.UsesShader(choices[d.Id])))
            foreach (var (game, asset) in definition.TextureOptions[choices[definition.Id].Color])
            {
                string path = Asset(asset);
                if (files.TryGetValue(game, out var prior) && prior != path) throw new InvalidDataException("Texture overlays both replace " + game + ". Combine their textures or convert a layer to the shader method.");
                files[game] = path;
            }
        var shaders = enabled.Where(d => d.UsesShader(choices[d.Id])).ToArray();
        if (shaders.Length == 0) return files;
        byte[]? shader = read("shader/sm5/shpk/skin.shpk");
        if (shader == null || Hash(shader) != Manifest.ShaderSourceHash)
            throw new InvalidDataException("The installed game skin shader differs from this overlay build. Rebuild the Aetherform overlay extension for this game version.");
        bool hasPrivateMaterials=false;
        foreach (string material in shaders.SelectMany(d => d.Masks.Keys).Concat(Manifest.MaterialCandidates).Distinct())
        {
            byte[]? source = files.TryGetValue(material, out var legacy) ? File.ReadAllBytes(legacy) : read(material);
            if (source == null) continue; // Optional race/material absent in this collection.
            // Body packages also carry hair materials (e.g. Bibo body hair).
            // They are not skin overlay targets and need no diffuse sampler.
            if(!AppearanceMaterial.IsSkin(source))continue;
            string diffuse;
            try{diffuse=AppearanceMaterial.DiffusePath(source);}
            catch(InvalidDataException ex){throw new InvalidDataException("Could not prepare skin overlay material "+material+": "+ex.Message,ex);}
            string layout=Manifest.MaterialLayouts.GetValueOrDefault(material,"");
            var layers = shaders.Where(d => d.Masks.ContainsKey(material)||d.DiffuseMasks.ContainsKey(diffuse)||d.DiffuseMasks.ContainsKey(layout)).ToArray();
            if(layers.Length==0)continue;
            if(layers.Length>4)throw new InvalidDataException("Up to four shader overlays can share a material.");
            var routes=layers.Select(d=>d.Masks.ContainsKey(material)?material:d.DiffuseMasks.ContainsKey(diffuse)?diffuse:layout).ToArray();
            var maskNames=layers.Select((d,i)=>d.PresetMasks.GetValueOrDefault(routes[i])?.GetValueOrDefault(choices[d.Id].Color)??d.Masks.GetValueOrDefault(routes[i])??d.DiffuseMasks[routes[i]]).ToArray();
            string path=CachedTexture("mask:"+string.Join('|',maskNames),()=>MaskTexture(maskNames.Select(n=>File.ReadAllBytes(Asset(n))).ToArray()));
            string game = "chara/aetherform/overlays/" + Path.GetFileName(path);
            var colors = Enumerable.Repeat(new Vector4(0, 0, 0, -1), 4).ToArray();
            for (int i = 0; i < layers.Length; i++)
            {
                colors[i] = layers[i].ResolveColor(choices[layers[i].Id]);
            }
            var palettes=Enumerable.Repeat(CachedTexture("white",()=>Texture([255,255,255,255],1,1)),4).ToArray();
            for(int i=0;i<layers.Length;i++)
            {
                var definition=layers[i];var choice=choices[definition.Id];bool paletteUsed=false;
                if(choice.Color=="Custom"&&definition.CustomMasks.TryGetValue(routes[i],out var regions))
                {
                    string key="custom:"+regions+":"+string.Join('|',Enumerable.Range(0,definition.ColorChannels.Length).Select(c=>definition.CustomColor(choice,c)));
                    palettes[i]=CachedTexture(key,()=>OverlayPalette.Custom(File.ReadAllBytes(Asset(regions)),definition,choice));paletteUsed=true;
                }
                else if(definition.PaletteImages.GetValueOrDefault(choice.Color)?.TryGetValue(routes[i],out var palette)==true)
                {palettes[i]=CachedTexture("preset:"+palette,()=>OverlayPalette.Preset(File.ReadAllBytes(Asset(palette))));paletteUsed=true;}
                if(paletteUsed)colors[i]=new(1,1,1,3);
            }
            // Only the clan-mark definition supplies cleaned native diffuse maps.
            if (layers.Any(d => d.Id == "clan-marks") && Manifest.CleanDiffuse.TryGetValue(material, out var clean)
                && Manifest.CleanMaterialHashes.GetValueOrDefault(material) == Hash(source) && !files.ContainsKey(AppearanceMaterial.DiffusePath(source)))
            {
                string cleanGame = "chara/aetherform/overlays/" + Path.GetFileName(clean);
                source = AppearanceMaterial.Diffuse(source, cleanGame); files[cleanGame] = Asset(clean);
            }
            if(bake!=null)
            {
                token.ThrowIfCancellationRequested();
                byte[] TextureBytes(string name)=>files.TryGetValue(name,out var local)?File.ReadAllBytes(local):
                    read(name)??throw new InvalidDataException("Missing texture for "+material+": "+name+". Use shader mode.");
                var diffuseName=AppearanceMaterial.DiffusePath(source);
                var baseBytes=TextureBytes(diffuseName);
                bool linked=colors.Any(c=>c.W is 1 or 2 or 4);
                var normalBytes=linked?TextureBytes(AppearanceMaterial.NormalPath(source)):null;
                var key=string.Join('|',Hash(baseBytes),normalBytes==null?"":Hash(normalBytes),path,
                    string.Join('|',palettes),Hash(System.Runtime.InteropServices.MemoryMarshal.AsBytes(colors.AsSpan()).ToArray()),
                    linked?System.Text.Json.JsonSerializer.Serialize(bake,new System.Text.Json.JsonSerializerOptions{IncludeFields=true}):"");
                if(!baked.TryGetValue(key,out var pair)||!File.Exists(pair.Diffuse)||pair.Normal!=null&&!File.Exists(pair.Normal))
                {
                    var result=SkinBaker.Bake(baseBytes,normalBytes,File.ReadAllBytes(path),colors,
                        palettes.Select((p,i)=>colors[i].W==3?File.ReadAllBytes(p):null).ToArray(),bake,token);
                    pair=(Store(result.Diffuse,".tex"),result.Normal==null?null:Store(result.Normal,".tex"));
                    baked[key]=pair;
                }
                string Publish(string file)
                {
                    string route="chara/aetherform/baked/"+Path.GetFileName(file);
                    files[route]=file;
                    return route;
                }
                source=AppearanceMaterial.Diffuse(source,Publish(pair.Diffuse));
                if(pair.Normal!=null)source=AppearanceMaterial.Normal(source,Publish(pair.Normal));
                files[material]=Store(source,".mtrl");
                if(diffuseName.StartsWith("chara/aetherform/overlays/",StringComparison.Ordinal))files.Remove(diffuseName);
                continue;
            }
            hasPrivateMaterials=true;
            source=AppearanceMaterial.Shader(source,AppearanceMaterial.PrivateShader);
            source=AppearanceMaterial.Overlay(source, game, Manifest.Sampler, Manifest.Parameters, colors);
            for(int i=0;i<Manifest.PaletteSamplers.Length;i++)
            {
                string paletteGame="chara/aetherform/overlays/"+Path.GetFileName(palettes[i]);files[paletteGame]=palettes[i];
                source=AppearanceMaterial.AddTexture(source,paletteGame,Manifest.PaletteSamplers[i]);
            }
            files[material] = Store(source, ".mtrl"); files[game] = path;
        }
        if(hasPrivateMaterials)files[AppearanceMaterial.ShaderPath]=Asset(Manifest.Shader);
        return files;
    }

    internal static byte[] MaskTexture(byte[][] masks)
    {
        if (masks.Length is < 1 or > 4 || masks.Any(m=>m.Length<8)) throw new InvalidDataException("Invalid overlay layer count or mask header.");
        masks=masks.Select(OverlayBinary.Decode).ToArray();
        foreach (var mask in masks)
        {
            int w=BitConverter.ToUInt16(mask,4),h=BitConverter.ToUInt16(mask,6);
            if(w is <1 or >4096||h is <1 or >4096||mask.Length!=8+w*h||BitConverter.ToUInt32(mask,0)!=0x314D4641)
                throw new InvalidDataException("Invalid overlay mask dimensions or data.");
        }
        int width=masks.Max(m=>BitConverter.ToUInt16(m,4)),height=masks.Max(m=>BitConverter.ToUInt16(m,6));
        var rgba = new byte[width * height * 4];
        for(int layer=0;layer<masks.Length;layer++)
        {
            byte[] mask=masks[layer];int w=BitConverter.ToUInt16(mask,4),h=BitConverter.ToUInt16(mask,6);
            if(w==width&&h==height){for(int i=0;i<width*height;i++)rgba[i*4+layer]=mask[8+i];continue;}
            // Masks share normalized UV coordinates, but face and body artwork
            // can have different resolutions. Resample coverage independently.
            for(int y=0;y<height;y++)for(int x=0;x<width;x++)
            {
                float u=Math.Clamp((x+.5f)*w/width-.5f,0,w-1),v=Math.Clamp((y+.5f)*h/height-.5f,0,h-1);
                int x0=(int)u,y0=(int)v,x1=Math.Min(x0+1,w-1),y1=Math.Min(y0+1,h-1);float fx=u-x0,fy=v-y0;
                float top=mask[8+y0*w+x0]*(1-fx)+mask[8+y0*w+x1]*fx,bottom=mask[8+y1*w+x0]*(1-fx)+mask[8+y1*w+x1]*fx;
                rgba[(y*width+x)*4+layer]=(byte)MathF.Round(top*(1-fy)+bottom*fy);
            }
        }
        return Texture(rgba, width, height);
    }
    internal static byte[] Texture(byte[] rgba, int width, int height,bool colorMips=false)
    {
        if(width is <1 or >4096||height is <1 or >4096||rgba.Length!=width*height*4)throw new InvalidDataException("Invalid overlay texture.");
        using var output = new MemoryStream(); output.Write(new byte[80]); var offsets = new List<int>();
        int w = width, h = height;
        while (true)
        {
            offsets.Add((int)output.Length);
            // Palette RGB is stored premultiplied so bilinear/trilinear filtering
            // cannot mix transparent black into the authored ink. The shader
            // divides by sampled alpha; mask textures keep their data channels.
            for (int i = 0; i < w * h; i++)
            {
                byte Channel(int c)=>(byte)(colorMips?(rgba[4*i+c]*rgba[4*i+3]+127)/255:rgba[4*i+c]);
                output.Write(new[] { Channel(2), Channel(1), Channel(0), rgba[4*i+3] });
            }
            if (w == 1 && h == 1) break;
            int nw = Math.Max(1, w / 2), nh = Math.Max(1, h / 2); var next = new byte[nw * nh * 4];
            for (int y = 0; y < nh; y++) for (int x = 0; x < nw; x++) for (int c = 0; c < 4; c++)
            {
                int total = 0, count = 0;
                for (int yy = y * 2; yy < Math.Min(h, y * 2 + 2); yy++) for (int xx = x * 2; xx < Math.Min(w, x * 2 + 2); xx++)
                {
                    int weight=colorMips&&c<3?rgba[(yy*w+xx)*4+3]:1;
                    total += rgba[(yy * w + xx) * 4 + c]*weight;count+=weight;
                }
                next[(y * nw + x) * 4 + c] = count>0?(byte)((total + count / 2) / count):(byte)0;
            }
            rgba = next; w = nw; h = nh;
        }
        byte[] b = output.ToArray(); BitConverter.GetBytes(0x800000u).CopyTo(b, 0); BitConverter.GetBytes(5200u).CopyTo(b, 4);
        BitConverter.GetBytes((ushort)width).CopyTo(b, 8); BitConverter.GetBytes((ushort)height).CopyTo(b, 10); BitConverter.GetBytes((ushort)1).CopyTo(b, 12); BitConverter.GetBytes((ushort)offsets.Count).CopyTo(b, 14);
        BitConverter.GetBytes(Math.Min(1, offsets.Count - 1)).CopyTo(b, 20); BitConverter.GetBytes(Math.Min(2, offsets.Count - 1)).CopyTo(b, 24);
        for (int i = 0; i < offsets.Count; i++) BitConverter.GetBytes(offsets[i]).CopyTo(b, 28 + i * 4);
        return b;
    }
}
