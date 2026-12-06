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
    public List<OverlayDefinition> Overlays { get; set; } = [];
    public Dictionary<string, string> CleanDiffuse { get; set; } = [];
    public Dictionary<string, string> CleanMaterialHashes { get; set; } = [];
    public Dictionary<string, string> MaterialTemplates { get; set; } = [];
    public Dictionary<string, string> Tails { get; set; } = [];
    public Dictionary<string, string> ReplacementEars { get; set; } = [];
    public Dictionary<string, string> HighlightTips { get; set; } = [];
    public Dictionary<string, ModelRecipe> Models { get; set; } = [];
    public Dictionary<string, string> Hashes { get; set; } = [];
}

internal sealed class ModelRecipe
{
    public string SourceHash { get; set; } = "";
    public string ResultHash { get; set; } = "";
    public string Patch { get; set; } = "";
}

internal sealed class AppearanceAssets
{
    internal AppearanceManifest Manifest { get; }
    internal string Root { get; }
    private readonly string cache;
    internal AppearanceAssets(string archive, string directory, CancellationToken cancellation=default)
    {
        string hash = Hash(File.ReadAllBytes(archive));
        Root = Path.Combine(directory, "assets", hash); cache = Path.Combine(directory, "generated");
        using var zip = ZipFile.OpenRead(archive);
        Manifest = JsonSerializer.Deserialize<AppearanceManifest>(zip.GetEntry("appearance.json")!.Open())!;
        if (Manifest.Schema != 1 || Manifest.Parameters.Length != 4) throw new InvalidDataException("Unsupported appearance catalogue.");
        Directory.CreateDirectory(Root); Directory.CreateDirectory(cache);
        foreach (var (relative, expected) in Manifest.Hashes)
        {
            cancellation.ThrowIfCancellationRequested();
            string path = SafePath(Root, relative);
            if (File.Exists(path) && Hash(File.ReadAllBytes(path)) == expected) continue;
            var entry = zip.GetEntry(relative) ?? throw new InvalidDataException("Missing appearance asset: " + relative);
            using var input = entry.Open(); using var bytes = new MemoryStream(); input.CopyTo(bytes);
            if (Hash(bytes.ToArray()) != expected) throw new InvalidDataException("Corrupt appearance asset: " + relative);
            Directory.CreateDirectory(Path.GetDirectoryName(path)!); File.WriteAllBytes(path, bytes.ToArray());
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
        if (!File.Exists(path)||Hash(File.ReadAllBytes(path))!=hash) File.WriteAllBytes(path, bytes);
        return path;
    }
    internal Dictionary<string, string> Files(Dictionary<string, string> files) => files.ToDictionary(p => p.Key, p => Asset(p.Value));

    // Recipes contain copies from a verified original plus small literal insertions.
    // Original hair/face model files are read from the game, never shipped in this pack.
    internal string Generate(ModelRecipe recipe, byte[] original)
    {
        if (Hash(original) != recipe.SourceHash) throw new InvalidDataException("The game model changed; its Aetherform ear recipe needs updating.");
        string ready = Path.Combine(cache, recipe.ResultHash + ".mdl");
        if (File.Exists(ready) && Hash(File.ReadAllBytes(ready)) == recipe.ResultHash) return ready;
        byte[] result = ApplyRecipe(original, File.ReadAllBytes(Asset(recipe.Patch)));
        if (Hash(result) != recipe.ResultHash) throw new InvalidDataException("Ear recipe result failed verification.");
        File.WriteAllBytes(ready, result); return ready;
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
            if (definition.UsesShader(choice)) definition.ResolveColor(choice);
            else if (!definition.TextureOptions.ContainsKey(choice.Color)) throw new InvalidDataException("Unknown texture overlay preset: " + choice.Color);
        }
        foreach (string material in Manifest.Overlays.SelectMany(d => d.Masks.Keys).Distinct())
            if (Manifest.Overlays.Count(d => choices.GetValueOrDefault(d.Id) is { Enabled: true } c && d.UsesShader(c) && d.Masks.ContainsKey(material)) > 4)
                throw new InvalidDataException("Up to four shader overlays can share a material.");
    }
    internal Dictionary<string, string> Overlays(Dictionary<string, OverlayChoice> choices, Func<string, byte[]?> read)
    {
        Validate(choices);
        var enabled = Manifest.Overlays.Where(d => choices.GetValueOrDefault(d.Id)?.Enabled == true).ToArray();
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
            throw new InvalidDataException("The active skin shader differs from the supported game shader. Disable the conflicting shader or rebuild the Aetherform overlay extension.");
        foreach (string material in shaders.SelectMany(d => d.Masks.Keys).Distinct())
        {
            var layers = shaders.Where(d => d.Masks.ContainsKey(material)).ToArray();
            byte[]? source = files.TryGetValue(material, out var legacy) ? File.ReadAllBytes(legacy) : read(material);
            if (source == null) continue; // Optional race/material absent in this collection.
            var masks = layers.Select(d => File.ReadAllBytes(Asset(d.Masks[material]))).ToArray();
            byte[] texture = MaskTexture(masks);
            string path = Store(texture, ".tex"), game = "chara/aetherform/overlays/" + Path.GetFileName(path);
            var colors = Enumerable.Repeat(new Vector4(0, 0, 0, -1), 4).ToArray();
            for (int i = 0; i < layers.Length; i++) colors[i] = layers[i].ResolveColor(choices[layers[i].Id]);
            // Only the clan-mark definition supplies cleaned native diffuse maps.
            if (layers.Any(d => d.Id == "clan-marks") && Manifest.CleanDiffuse.TryGetValue(material, out var clean)
                && Manifest.CleanMaterialHashes.GetValueOrDefault(material) == Hash(source) && !files.ContainsKey(AppearanceMaterial.DiffusePath(source)))
            {
                string cleanGame = "chara/aetherform/overlays/" + Path.GetFileName(clean);
                source = AppearanceMaterial.Diffuse(source, cleanGame); files[cleanGame] = Asset(clean);
            }
            source=AppearanceMaterial.Shader(source,"aetherform_skin.shpk");
            files[material] = Store(AppearanceMaterial.Overlay(source, game, Manifest.Sampler, Manifest.Parameters, colors), ".mtrl"); files[game] = path;
        }
        files["shader/sm5/shpk/aetherform_skin.shpk"] = Asset(Manifest.Shader);
        return files;
    }

    internal static byte[] MaskTexture(byte[][] masks)
    {
        if (masks.Length is < 1 or > 4 || masks.Any(m=>m.Length<8)) throw new InvalidDataException("Invalid overlay layer count or mask header.");
        int width = BitConverter.ToUInt16(masks[0], 4), height = BitConverter.ToUInt16(masks[0], 6);
        if (width is < 1 or > 4096 || height is < 1 or > 4096) throw new InvalidDataException("Invalid overlay mask dimensions.");
        foreach (var mask in masks)
            if (mask.Length != 8 + width * height || BitConverter.ToUInt32(mask, 0) != 0x314D4641 || BitConverter.ToUInt16(mask, 4) != width || BitConverter.ToUInt16(mask, 6) != height)
                throw new InvalidDataException("Overlay mask dimensions must match for a shared material.");
        var rgba = new byte[width * height * 4];
        for (int i = 0; i < width * height; i++) for (int layer = 0; layer < masks.Length; layer++) rgba[i * 4 + layer] = masks[layer][8 + i];
        return Texture(rgba, width, height);
    }
    internal static byte[] Texture(byte[] rgba, int width, int height)
    {
        if(width is <1 or >4096||height is <1 or >4096||rgba.Length!=width*height*4)throw new InvalidDataException("Invalid overlay texture.");
        using var output = new MemoryStream(); output.Write(new byte[80]); var offsets = new List<int>();
        int w = width, h = height;
        while (true)
        {
            offsets.Add((int)output.Length);
            for (int i = 0; i < w * h; i++) output.Write(new[] { rgba[4 * i + 2], rgba[4 * i + 1], rgba[4 * i], rgba[4 * i + 3] });
            if (w == 1 && h == 1) break;
            int nw = Math.Max(1, w / 2), nh = Math.Max(1, h / 2); var next = new byte[nw * nh * 4];
            for (int y = 0; y < nh; y++) for (int x = 0; x < nw; x++) for (int c = 0; c < 4; c++)
            {
                int total = 0, count = 0;
                for (int yy = y * 2; yy < Math.Min(h, y * 2 + 2); yy++) for (int xx = x * 2; xx < Math.Min(w, x * 2 + 2); xx++) { total += rgba[(yy * w + xx) * 4 + c]; count++; }
                next[(y * nw + x) * 4 + c] = (byte)((total + count / 2) / count);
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
