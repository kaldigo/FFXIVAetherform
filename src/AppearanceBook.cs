using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Aetherform;

// Each group has exclusive ownership of its game paths. Never renumber options:
// Penumbra persists their positions even in collections we are not controlling.
internal sealed class AppearanceBook
{
    internal const string BaseGroup="Body source";
    internal const string OriginalBase="Original",PreparedBase="Prepared";
    public const string Prefix="AF Prepared ";
    internal static readonly string[] Groups=["Body","Hands","Feet","Fingernails","Toenails","Physics","Skeleton","Skin","Shader","Ears","Tails","Skin textures"];
    public Dictionary<string,List<Choice>> Options {get;set;}=[];
    public Dictionary<string,string[]> Plans {get;set;}=[];
    public Dictionary<string,Dictionary<string,long>> Dependencies {get;set;}=[];
    public string? Standalone {get;set;} // legacy collection books
    public Dictionary<string,Dictionary<string,string>> Requests {get;set;}=[];
    public Dictionary<Guid,string> Defaults {get;set;}=[];
    public Dictionary<Guid,Dictionary<string,string>> Sources {get;set;}=[];
    public Dictionary<string,Dictionary<string,string>> SkinSources {get;set;}=[];
    public Dictionary<Guid,string> Libraries {get;set;}=[];
    internal Dictionary<string,string> InputsFor(Guid id)
    {
        if(!Sources.TryGetValue(id,out var inputs))Sources[id]=inputs=new();
        return inputs;
    }
    public Dictionary<string,string> Inputs {get;set;}=[];
    public record Choice(string Name,SortedDictionary<string,string> Files,SortedDictionary<string,string> FileSwaps,JsonArray Manipulations);
    internal static string Hash(string text)=>Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(text))).ToLowerInvariant();
    internal static string Group(string path)
    {
        var p=path.ToLowerInvariant();
        if(p.EndsWith(".phyb"))return "Physics";
        if(p.EndsWith(".sklb")||p.EndsWith(".skp")||p.EndsWith(".pbd"))return "Skeleton";
        if(p=="shader/sm5/shpk/aetherform_legacy.shpk")return "Skin";
        if(p.EndsWith(".shpk"))return "Shader";
        if(p.Contains("/obj/tail/"))return "Tails";
        if(p.Contains("/obj/zear/")||p.Contains("/obj/ear/"))return "Ears";
        if(p.EndsWith(".mtrl")&&p.Contains("finger"))return "Fingernails";
        if(p.EndsWith(".mtrl")&&p.Contains("toe"))return "Toenails";
        if(p.EndsWith("_glv.mdl"))return "Hands";
        if(p.EndsWith("_sho.mdl"))return "Feet";
        if(p.EndsWith(".mdl"))return "Body";
        // Masks and palettes are referenced by the generated skin materials.
        if(p.StartsWith("chara/aetherform/baked/"))return "Skin";
        if(p.EndsWith(".tex")&&!p.StartsWith("chara/aetherform/overlays/"))return "Skin textures";
        return "Skin";
    }
    internal static string Folder(Guid collection)=>Prefix+collection.ToString("N");
    const string Index="prepared-v1.json";
    internal static AppearanceBook Read(string dir)
    {
        if(!Directory.Exists(dir))return new();
        if(!File.Exists(Path.Combine(dir,Index)) || (File.GetAttributes(dir)&FileAttributes.ReparsePoint)!=0)
            throw new InvalidDataException("Unrecognised prepared mod directory. No files changed.");
        var book=JsonSerializer.Deserialize<AppearanceBook>(File.ReadAllBytes(Path.Combine(dir,Index)))??throw new InvalidDataException();
        foreach(var g in Groups)
        {
            var options=book.Options[g];
            for(int i=0;i<options.Count;i++)
                options[i]=options[i] with { Files=new(options[i].Files,StringComparer.Ordinal),
                    FileSwaps=new(options[i].FileSwaps,StringComparer.Ordinal) };
            if(options.Count==0||options[0].Name!="Off")throw new InvalidDataException("Invalid prepared option index.");
            foreach(var file in options.SelectMany(x=>x.Files.Values))
                if(!System.Text.RegularExpressions.Regex.IsMatch(file,@"^files[\\/][0-9a-f]{64}\.[a-z0-9]+$"))throw new InvalidDataException("Invalid prepared path.");
        }
        return book;
    }
    public Dictionary<string,string> LegacySkins {get;set;}=[];
    internal string SkinFor(string skin,bool marked)
    {
        if(marked)return LegacySkins.GetValueOrDefault(skin,skin);
        return LegacySkins.FirstOrDefault(p=>p.Value==skin).Key??skin;
    }
    internal string[] Selection(string key,bool marked)
    {
        var names=(string[])Plans[key].Clone();
        if(names.Length!=Groups.Length)throw new InvalidDataException("Invalid appearance selection.");
        int skin=Array.IndexOf(Groups,"Skin");
        names[skin]=SkinFor(names[skin],marked);
        return names;
    }
    internal IEnumerable<(string Group,string Before,string After)> Changes(string key,Dictionary<string,List<string>>? current,bool marked=false)
    {
        var names=Selection(key,marked);
        if(names.Length!=Groups.Length)throw new InvalidDataException("Invalid appearance selection.");
        for(int i=0;i<Groups.Length;i++)
        {
            string group=Groups[i],next=names[i];
            var prior=current?.GetValueOrDefault(group)?.FirstOrDefault()??"Off";
            if(!Options[group].Any(o=>o.Name==next))throw new InvalidDataException("Missing prepared option for "+group);
            if(prior!=next)yield return (group,prior,next);
        }
    }

    internal Dictionary<string,string> Redirects(string dir,string key,bool marked=false)
    {
        var result=new Dictionary<string,string>(StringComparer.OrdinalIgnoreCase);
        foreach(var (group,_,name) in Changes(key,null,marked))
        {
            var selected=Options[group].Single(o=>o.Name==name);
            foreach(var (game,path) in selected.Files)result.Add(game,Path.Combine(dir,path));
            foreach(var (game,path) in selected.FileSwaps)result.Add(game,path);
        }
        return result;
    }

    // Only accept a copied model in the installed body's own content store.
    // Cache verified pairs, never just the name of the hash on disk.
    internal sealed class ModelCheck
    {
        private readonly Dictionary<string,(long Original,long Copy,long Length)> verified=new(StringComparer.OrdinalIgnoreCase);
        internal bool Matches(string folder,string resolved,string original)
        {
            if(!Path.IsPathFullyQualified(resolved)||!Path.IsPathFullyQualified(original))return false;
            if(!string.Equals(Path.GetDirectoryName(Path.GetFullPath(resolved)),Path.Combine(Path.GetFullPath(folder),"files"),StringComparison.OrdinalIgnoreCase)
                ||!Path.GetExtension(resolved).Equals(".mdl",StringComparison.OrdinalIgnoreCase))return false;
            var copy=new FileInfo(resolved);
            var source=new FileInfo(original);
            if(!copy.Exists||!source.Exists||source.Length!=copy.Length)return false;
            var stamp=(source.LastWriteTimeUtc.Ticks,copy.LastWriteTimeUtc.Ticks,source.Length);
            var key=original+"|"+resolved;
            if(verified.TryGetValue(key,out var prior)&&prior==stamp)return true;
            using var from=source.OpenRead();
            using var to=copy.OpenRead();
            var digest=SHA256.HashData(from);
            if(!Convert.ToHexString(digest).Equals(Path.GetFileNameWithoutExtension(resolved),StringComparison.OrdinalIgnoreCase)
                ||!digest.SequenceEqual(SHA256.HashData(to)))return false;
            if(verified.Count>=128)verified.Clear();
            verified[key]=stamp;
            return true;
        }
    }

    internal sealed class Builder(string dir,CancellationToken token,bool unified=false)
    {
        internal readonly AppearanceBook Book=unified&&!File.Exists(Path.Combine(dir,Index))?new():Read(dir);
        private readonly byte[]? original=unified?File.ReadAllBytes(Path.Combine(dir,"meta.json")):null;
        internal string? ImportLegacy(string folder,Dictionary<string,List<string>> settings,Guid id)
        {
            var old=Read(folder);
            var plan=old.Plans.FirstOrDefault(pair=>pair.Value.Length==Groups.Length&&
                Groups.Select((group,i)=>(settings.GetValueOrDefault(group)?.FirstOrDefault()??"Off")==pair.Value[i]).All(x=>x));
            if(plan.Key==null)return null;
            var redirects=old.Redirects(folder,plan.Key);
            var geometry=old.Options["Body"].Single(o=>o.Name==plan.Value[0]);
            Add(plan.Key,redirects,geometry.Manipulations.DeepClone().AsArray());
            Book.Sources[id]=new(old.Inputs);
            if(old.Standalone==plan.Key)Book.Defaults[id]=plan.Key;
            return plan.Key;
        }
        private readonly Dictionary<string,string> copies=new(StringComparer.OrdinalIgnoreCase);
        private readonly Dictionary<string,string> sources=new();
        internal int NewOptions,NewFiles;
        private static long Stamp(string file)=>File.GetLastWriteTimeUtc(file).Ticks;
        internal bool Current(string key)
        {
            if(!Book.Plans.TryGetValue(key,out var names)||names.Length!=Groups.Length||
               !Book.Dependencies.TryGetValue(key,out var inputs))return false;
            foreach(var (path,time) in inputs)
            {
                token.ThrowIfCancellationRequested();
                if(!File.Exists(path)||Stamp(path)!=time)return false;
            }
            for(int i=0;i<Groups.Length;i++)
            {
                var choice=Book.Options[Groups[i]].FirstOrDefault(o=>o.Name==names[i]);
                if(choice==null||choice.Files.Values.Any(path=>!File.Exists(Path.Combine(dir,path))))return false;
                if(Groups[i]=="Skin"&&Book.LegacySkins.TryGetValue(names[i],out var marked)&&
                   Book.Options["Skin"].FirstOrDefault(o=>o.Name==marked)?.Files.Values.All(path=>File.Exists(Path.Combine(dir,path)))!=true)return false;
            }
            return true;
        }
        private string Import(string file)
        {
            if(copies.TryGetValue(file,out var stored))return stored;
            using var stream=File.OpenRead(file);
            var ext=Path.GetExtension(file).ToLowerInvariant();
            if(!System.Text.RegularExpressions.Regex.IsMatch(ext,@"^\.[a-z0-9]+$"))throw new InvalidDataException("Unsupported asset extension.");
            var relative=Path.Combine("files",Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant()+ext);
            copies[file]=relative;
            sources[relative]=file;
            return relative;
        }
        internal void Add(string key,Dictionary<string,string> paths,JsonArray metadata,IEnumerable<string>? originals=null,Dictionary<string,string>? legacy=null)
        {
            var selected=new List<string>();
            if(paths.Keys.Any(g=>g.EndsWith("_top.mdl",StringComparison.OrdinalIgnoreCase)) !=
               paths.Keys.Any(g=>g.EndsWith("_dwn.mdl",StringComparison.OrdinalIgnoreCase)))
                throw new InvalidDataException("A body must include both upper and lower geometry.");
            var maps=Groups.ToDictionary(g=>g,g=>new Choice("",new(StringComparer.Ordinal),new(StringComparer.Ordinal),g=="Body"?metadata:[]));
            foreach(var (game,source) in paths)
            {
                token.ThrowIfCancellationRequested();
                var path=game.Replace('\\','/').ToLowerInvariant();
                if(path.Contains("..")||path.Contains(':')||path.StartsWith('/'))throw new InvalidDataException("Invalid game path.");
                var option=maps[Group(path)];
                if(Path.IsPathFullyQualified(source))option.Files.Add(path,Import(source));
                else option.FileSwaps.Add(path,source);
            }
            foreach(var g in Groups)
            {
                if(!Book.Options.TryGetValue(g,out var list))Book.Options[g]=list=[new("Off",new(),new(),[])];
                var data=maps[g];
                string name=data.Files.Count+data.FileSwaps.Count+data.Manipulations.Count==0?"Off":g+" "+Hash(JsonSerializer.Serialize(data))[..16];
                if(!list.Any(opt=>opt.Name==name)){list.Add(data with {Name=name});NewOptions++;}
                if(g=="Skin"&&legacy is {Count:>0})
                {
                    var alternate=data with {Files=new(data.Files,StringComparer.Ordinal)};
                    foreach(var (path,file) in legacy)alternate.Files[path.ToLowerInvariant()]=Import(file);
                    var marked=g+" "+Hash(JsonSerializer.Serialize(alternate))[..16];
                    if(!list.Any(opt=>opt.Name==marked)){list.Add(alternate with {Name=marked});NewOptions++;}
                    Book.LegacySkins[name]=marked;
                }
                selected.Add(name);
            }
            Book.Plans[key]=selected.ToArray();
            Book.Dependencies[key]=paths.Values.Concat(originals??[]).Where(Path.IsPathFullyQualified)
                .Distinct(StringComparer.OrdinalIgnoreCase).ToDictionary(file=>file,Stamp);
        }

        internal Publication Stage(bool dry)
        {
            var changes=new Dictionary<string,byte[]>();
            void Document(string file,object value)
            {
                var bytes=JsonSerializer.SerializeToUtf8Bytes(value);
                var path=Path.Combine(dir,file);
                if(!File.Exists(path)||!File.ReadAllBytes(path).SequenceEqual(bytes))changes[file]=bytes;
            }
            // Penumbra 1.7 reads v4 groups from meta.json. Older split
            // manifests are migrated on load, which would invalidate our index.
            var meta=original==null?null:JsonNode.Parse(original)!.AsObject();
            if(meta!=null&&(meta["Name"]?.GetValue<string>()!="Aetherform"||meta["AetherformManaged"]?.GetValue<int>()!=1||
                (meta["Groups"]!.AsArray().Count!=0&&meta["AetherformPrepared"]?.GetValue<int>()!=1)))
                throw new InvalidDataException("Expected the managed Aetherform body. Existing options were not changed.");
            string identity=meta==null?Path.GetFileName(dir)[Prefix.Length..]:meta["Identifier"]!.GetValue<string>();
            Guid Stable(string value)=>Guid.ParseExact(Hash(identity+"|"+value)[..32],"N");
            var groups=Groups.Select((g,i)=>new
            {
                Type="Single",Id=Stable(g),Name=g,Priority=i,DefaultSettings=0,
                Options=Book.Options[g].Select(option=>new
                {
                    Id=Stable(g+"|"+option.Name),option.Name,option.Files,option.FileSwaps,option.Manipulations
                })
            });
            if(meta!=null)
            {
                // Unconverted collections keep their original required files.
                // Prepared collections use only the selected generated assets.
                var fallback=meta["AetherformPrepared"]==null
                    ?meta["DefaultData"]?.DeepClone().AsObject()??new JsonObject()
                    :meta["Groups"]!.AsArray().OfType<JsonObject>().Single(g=>g["Name"]!.GetValue<string>()==BaseGroup)
                        ["Options"]![0]!.DeepClone().AsObject();
                fallback["Name"]=OriginalBase;
                fallback["Id"]=Stable("original");
                var options=JsonSerializer.SerializeToNode(groups)!.AsArray();
                options.Add(new JsonObject{
                    ["Type"]="Single",["Id"]=Stable(BaseGroup),["Name"]=BaseGroup,["DefaultSettings"]=0,
                    ["Options"]=new JsonArray(fallback,new JsonObject{
                        ["Id"]=Stable("prepared"),["Name"]=PreparedBase,["Files"]=new JsonObject(),
                        ["FileSwaps"]=new JsonObject(),["Manipulations"]=new JsonArray()})
                });
                meta["DefaultData"]=new JsonObject{["Files"]=new JsonObject(),["FileSwaps"]=new JsonObject(),["Manipulations"]=new JsonArray()};
                meta["AetherformPrepared"]=1;
                meta["Groups"]=options;
                Document("meta.json",meta);
            }
            else Document("meta.json",new
            {
                FileVersion=4,Identifier=Stable("mod"),Name="Aetherform - Prepared "+identity[..8],
                Author="Aetherform",Version="1.0.0",Description="Generated appearance resources. Manage via Aetherform.",
                Groups=groups
            });
            Document(Index,Book);
            string? stage=null;
            try
            {
                foreach(var (relative,source) in sources)
                {
                    token.ThrowIfCancellationRequested();
                    var target=Path.Combine(dir,relative);
                    if(File.Exists(target))
                    {
                        using var existing=File.OpenRead(target);
                        if(!Convert.ToHexString(SHA256.HashData(existing)).Equals(Path.GetFileNameWithoutExtension(relative),StringComparison.OrdinalIgnoreCase))
                            throw new InvalidDataException("Damaged prepared asset. Restore the generated mod before saving.");
                        continue;
                    }
                    NewFiles++;
                    if(dry)continue;
                    stage??=Path.Combine(Path.GetDirectoryName(dir)!,".af-stage-"+Guid.NewGuid().ToString("N"));
                    Directory.CreateDirectory(Path.Combine(stage,"files"));
                    var copy=Path.Combine(stage,relative);
                    Aether.IO.AtomicFile.Copy(source,copy);
                    using var check=File.OpenRead(copy);
                    if(!Convert.ToHexString(SHA256.HashData(check)).Equals(Path.GetFileNameWithoutExtension(relative),StringComparison.OrdinalIgnoreCase))
                        throw new IOException("Appearance input changed during preparation.");
                }
                if(!dry&&changes.Count>0)
                {
                    stage??=Path.Combine(Path.GetDirectoryName(dir)!,".af-stage-"+Guid.NewGuid().ToString("N"));
                    Directory.CreateDirectory(stage);
                    foreach(var (name,bytes) in changes) Aether.IO.AtomicFile.WriteAllBytes(Path.Combine(stage,name),bytes);
                }
                return new(dir,stage,changes.Keys.ToArray(),Book,NewOptions,NewFiles,original);
            }
            catch{if(stage!=null&&Directory.Exists(stage))Directory.Delete(stage,true);throw;}
        }
    }

    internal sealed record Publication(string DirectoryPath,string? Stage,string[] Changed,AppearanceBook Book,int Options,int Files,byte[]? Original=null):IDisposable
    {
        internal void Commit(Action<bool> register)
        {
            if(Original!=null&&!File.ReadAllBytes(Path.Combine(DirectoryPath,"meta.json")).SequenceEqual(Original))
                throw new IOException("The source body changed during preparation. Save again.");
            if(Stage==null)return;
            if(Directory.Exists(DirectoryPath)&&(File.GetAttributes(DirectoryPath)&FileAttributes.ReparsePoint)!=0)
                throw new IOException("Unexpected linked mod directory.");
            var dir=DirectoryPath;
            if(!Directory.Exists(dir))
            {
                Directory.Move(Stage,dir);
                try{register(true);}catch{Directory.Move(dir,Stage);throw;}
                return;
            }
            var done=new List<(string path,string? previous)>();
            try
            {
                var assets=Path.Combine(dir,"files");
                Directory.CreateDirectory(assets);
                if((File.GetAttributes(assets)&FileAttributes.ReparsePoint)!=0)throw new IOException("Unexpected linked asset directory.");
                if(Directory.Exists(Path.Combine(Stage,"files")))
                    foreach(var file in Directory.EnumerateFiles(Path.Combine(Stage,"files")))
                        Aether.IO.AtomicFile.Publish(file,Path.Combine(assets,Path.GetFileName(file)));
                foreach(var file in Changed)
                {
                    var target=Path.Combine(dir,file);
                    var backup=File.Exists(target)?Path.Combine(Stage,file+".old"):null;
                    if(backup!=null)Aether.IO.AtomicFile.Copy(target,backup);
                    Aether.IO.AtomicFile.Publish(Path.Combine(Stage,file),target);
                    done.Add((target,backup));
                }
                if(Changed.Any(f=>f!=Index)||Files>0)register(false);
            }
            catch
            {
                foreach(var (path,previous) in done.AsEnumerable().Reverse())
                    if(previous==null)Aether.IO.AtomicFile.Delete(path);else Aether.IO.AtomicFile.Publish(previous,path);
                register(false);
                throw;
            }
        }
        public void Dispose(){if(Stage!=null&&Directory.Exists(Stage))Directory.Delete(Stage,true);}
    }
}
