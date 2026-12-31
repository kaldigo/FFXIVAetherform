using System.IO.Compression;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Aetherform;

internal static class ManagedBody
{
    internal const string FileName="aetherform-settings.json";
    internal static bool IsManaged(JsonObject meta)=>meta["AetherformManaged"]?.GetValue<int>()==1||meta["Groups"] is JsonArray{Count:0};
    internal static string CataloguePath(string directory)=>IsManaged(ReadJson(Path.Combine(directory,"meta.json")))?Path.Combine(directory,FileName):Path.Combine(directory,"meta.json");
    internal static JsonObject ReadJson(string path)
    {
        using var input=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read|FileShare.Delete);
        return JsonNode.Parse(input)!.AsObject();
    }
    internal static JsonObject ReadCatalogue(string directory)
    {
        string path=CataloguePath(directory);var value=ReadJson(path);
        return path.EndsWith(FileName,StringComparison.Ordinal)?value["Catalogue"]!.AsObject():Clean(value);
    }
    internal static JsonObject Clean(JsonObject meta)
    {
        var result=meta.DeepClone().AsObject();var groups=result["Groups"]!.AsArray();
        foreach(var group in groups.OfType<JsonObject>().Where(g=>g["Name"]!.GetValue<string>().StartsWith(BodyConfiguration.NotePrefix,StringComparison.Ordinal)||g["Name"]!.GetValue<string>().StartsWith("Aetherform managed:",StringComparison.Ordinal)).ToArray())groups.Remove(group);
        result.Remove("PageNames");return result;
    }
    internal static JsonObject Record(JsonObject catalogue,PresetBook book)=>new()
    {
        ["Schema"]=1,["BodyVersion"]=catalogue["Version"]?.DeepClone(),["Catalogue"]=Clean(catalogue),["Presets"]=JsonSerializer.SerializeToNode(book)
    };
    internal static byte[] Encode(JsonObject value)=>Encoding.UTF8.GetBytes(value.ToJsonString(new(){WriteIndented=true}));
    internal static void Write(string path,JsonObject value)=>Aether.IO.AtomicFile.WriteAllBytes(path,Encode(value));
    internal sealed record Resolved(JsonObject Data)
    {
        internal Dictionary<string,string> Paths(string directory)
        {
            var result=new Dictionary<string,string>(StringComparer.OrdinalIgnoreCase);string root=Path.GetFullPath(directory)+Path.DirectorySeparatorChar;
            foreach(var pair in Data["Files"]!.AsObject())
            {
                string path=Path.GetFullPath(Path.Combine(directory,pair.Value!.GetValue<string>().Replace('\\',Path.DirectorySeparatorChar)));
                if(!path.StartsWith(root,StringComparison.OrdinalIgnoreCase))throw new InvalidDataException("Body file escapes the installed directory.");
                result[pair.Key]=path;
            }
            foreach(var pair in Data["FileSwaps"]!.AsObject())result[pair.Key]=pair.Value!.GetValue<string>();
            return result;
        }
        internal string Manipulations()
        {
            if(Data["Manipulations"]!.AsArray().Count==0)return "";
            using var bytes=new MemoryStream();
            using(var gzip=new GZipStream(bytes,CompressionLevel.Fastest,true))
            {gzip.WriteByte(0);gzip.Write(Encoding.UTF8.GetBytes(Data["Manipulations"]!.ToJsonString()));}
            return Convert.ToBase64String(bytes.ToArray());
        }
    }
    internal static Resolved Resolve(JsonObject catalogue,IReadOnlyDictionary<string,List<string>> desired,Func<int,int>? variantCount=null)
    {
        var files=new JsonObject();var swaps=new JsonObject();var manipulations=new Dictionary<string,JsonObject>();
        static string Identity(JsonObject entry)
        {
            var id=entry["Manipulation"]!.AsObject();var identity=new JsonObject();
            foreach(var pair in id.Where(p=>p.Key!="Entry").OrderBy(p=>p.Key,StringComparer.Ordinal))identity[pair.Key]=pair.Value?.DeepClone();
            return entry["Type"]!.ToJsonString()+identity.ToJsonString();
        }
        void AddManip(JsonObject entry)=>manipulations[Identity(entry)]=entry.DeepClone().AsObject();
        void Add(JsonObject? data)
        {
            if(data==null)return;
            if(data["Files"] is JsonObject redirects)foreach(var pair in redirects){files[pair.Key]=pair.Value?.DeepClone();swaps.Remove(pair.Key);}
            if(data["FileSwaps"] is JsonObject redirects2)foreach(var pair in redirects2){swaps[pair.Key]=pair.Value?.DeepClone();files.Remove(pair.Key);}
            if(data["Manipulations"] is JsonArray entries)foreach(var entry in entries.OfType<JsonObject>())AddManip(entry);
        }
        Add(catalogue["DefaultData"] as JsonObject);
        foreach(var group in catalogue["Groups"]!.AsArray().OfType<JsonObject>().OrderBy(g=>g["Priority"]?.GetValue<int>()??0))
        {
            string name=group["Name"]!.GetValue<string>(),type=group["Type"]?.GetValue<string>()??"Single";
            var options=group["Options"]!.AsArray().OfType<JsonObject>().ToArray();
            var selected=desired.GetValueOrDefault(name)??[];
            bool replacement=BodySelection.Replacement(name) is {} key&&!BodySelection.Enabled(desired,key);
            if(replacement)continue;
            ulong mask=0;for(int i=0;i<options.Length&&i<64;i++)if(selected.Contains(options[i]["Name"]!.GetValue<string>()))mask|=1UL<<i;
            if(type=="Combining")
            {
                var containers=group["Containers"] as JsonArray??throw new InvalidDataException("Missing combining body data: "+name);if(mask>=(ulong)containers.Count)throw new InvalidDataException("Invalid combining body choice: "+name);
                Add(containers[(int)mask]!.AsObject());
            }
            else if(type=="Imc")
            {
                var identifier=group["Identifier"]!.AsObject();var entry=group["DefaultEntry"]!.DeepClone().AsObject();
                int attributes=entry["AttributeMask"]!.GetValue<int>();
                for(int i=0;i<options.Length;i++)if((mask&(1UL<<i))!=0)attributes^=options[i]["AttributeMask"]!.GetValue<int>();
                entry["AttributeMask"]=attributes;
                int primary=identifier["PrimaryId"]!.GetValue<int>();bool all=group["AllVariants"]?.GetValue<bool>()??false;
                int count=all?(variantCount?.Invoke(primary)??1):0;
                var variants=all&&count>0?Enumerable.Range(0,count+1):[identifier["Variant"]!.GetValue<int>()];
                foreach(int variant in variants)AddManip(new JsonObject{["Type"]="Imc",["Manipulation"]=new JsonObject
                {["ObjectType"]=identifier["ObjectType"]!.DeepClone(),["PrimaryId"]=primary,["Variant"]=variant,["EquipSlot"]=identifier["EquipSlot"]!.DeepClone(),["Entry"]=entry.DeepClone()}});
            }
            else if(type is "Single" or "Multi")foreach(var option in options.Where(o=>selected.Contains(o["Name"]!.GetValue<string>())))Add(option);
            else throw new InvalidDataException("Unsupported managed body group: "+name);
        }
        foreach(var pair in manipulations.Where(p=>p.Value["Type"]?.GetValue<string>()=="Imc").ToArray())
        {
            var id=pair.Value["Manipulation"]!;int primary=id["PrimaryId"]!.GetValue<int>();string slot=id["EquipSlot"]?.GetValue<string>()??"";
            string? replacement=primary==0?BodySelection.Smallclothes:primary==279?BodySelection.Emperors:null;
            if(replacement!=null&&slot is "Hands" or "Feet"&&!BodySelection.Enabled(desired,replacement))manipulations.Remove(pair.Key);
        }
        return new(new JsonObject{["Files"]=files,["FileSwaps"]=swaps,["Manipulations"]=new JsonArray(manipulations.Values.Select(m=>(JsonNode)m).ToArray())});
    }
    internal static JsonObject Flatten(JsonObject catalogue,Func<int,int>? variantCount=null)
    {
        var result=catalogue.DeepClone().AsObject();var defaults=new BodyConfiguration(catalogue).Migrate(new Dictionary<string,List<string>>()).Choices;
        defaults[BodySelection.Smallclothes]=["Off"];defaults[BodySelection.Emperors]=["Off"];
        var required=catalogue.DeepClone().AsObject();
        required["Groups"]=new JsonArray(catalogue["Groups"]!.AsArray().OfType<JsonObject>().Where(g=>g["Name"]!.GetValue<string>()=="Required Files").Select(g=>g.DeepClone()).ToArray());
        result["DefaultData"]=Resolve(required,defaults,variantCount).Data;
        result["Groups"]=new JsonArray();result.Remove("PageNames");result["AetherformManaged"]=1;
        result["Description"]=(catalogue["Description"]?.GetValue<string>()??"")+"\n\nConfigure this body in /aetherform.";
        return result;
    }
}
