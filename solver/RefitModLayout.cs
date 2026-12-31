using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Aetherform.Geometry;

// Shared publication contract for vanilla, family and instruction-authored fits.
// Source selections are provenance, never a cloned user-facing option catalogue.
public static partial class RefitModLayout
{
    public const int Version=2;
    public const string Sizes="Sizes";
    public const string Options="Options";
    public const string NoFit="No fit";
    private static int RealSizes(JsonObject meta)=>SizeGroup(meta)["Options"]!.AsArray()
        .Count(o=>o?["Name"]?.GetValue<string>()!=NoFit);
    public static bool EnsureEmptySize(JsonObject meta)
    {
        var sizes=SizeGroup(meta)["Options"]!.AsArray();
        if(sizes.Any(o=>o?["Name"]?.GetValue<string>()==NoFit))return false;
        var empty=EmptyData();
        empty["Name"]=NoFit;
        empty["Id"]=StableId("af-size|"+NoFit);
        sizes.Add(empty); // preserve existing option indices in every collection
        return true;
    }
    private static readonly JsonSerializerOptions Json=new(){WriteIndented=true};
    public static string StableId(string value)=>new Guid(SHA256.HashData(Encoding.UTF8.GetBytes(value)).AsSpan(0,16)).ToString();
    private static string Hash(byte[] bytes)=>Convert.ToHexStringLower(SHA256.HashData(bytes));
    public static string Size(string top,string bottom,IEnumerable<string>? modifiers=null)
    {
        string Read(string label)
        {
            var matches=Regex.Matches(label,@"\b(XS|Small|Medium|Large)\b",RegexOptions.IgnoreCase);
            if(matches.Count!=1)throw new InvalidDataException("Unrecognised AF size: "+label);
            return matches[0].Value.ToLowerInvariant() switch{"xs"=>"XS","small"=>"Small","medium"=>"Medium",_=>"Large"};
        }
        var active=(modifiers??[]).ToHashSet(StringComparer.OrdinalIgnoreCase);
        var extras=new[]{"Hip Dips","Soft Butt"}.Where(active.Contains);
        return string.Join(" + ",new[]{Read(top)+" | "+Read(bottom)}.Concat(extras));
    }
    // Stable V4 retains labels containing the size separator when it rewrites a
    // shared mod. Keep the V5 namespace distinct while allowing users to opt out.
    public static string ShapePreset(string layout,string digest,bool useV5)
    {
        string label=(useV5?"V5 ":"V4 ")+layout+(useV5?" | ":" ")+digest[..16];
        if(!ShapeSize(label))throw new InvalidDataException("Unsupported refit shape: "+layout);
        return label;
    }
    // Also accept the original 0.5.0.0 preset when reading a pending request.
    internal static bool ShapeSize(string name)=>Regex.IsMatch(name,@"\A(?:V4 (?:female|standard|highlander) |V5 female (?:\| )?)[a-f0-9]{16}\z");
    public static string SizeFromPreset(string preset)
    {
        if(ShapeSize(preset))return preset;
        var labels=preset.Split(" / ");
        if(labels.Length<2)throw new InvalidDataException("A refit size needs both top and bottom labels");
        return Size(labels[0],labels[1],labels.Skip(2));
    }
    public static string Choice(string name)=>"[AL] "+Regex.Replace(name.Trim(),@"^(\[AL\]\s*)+","",RegexOptions.IgnoreCase).Trim();
    public static JsonObject EmptyData()=>new(){["Files"]=new JsonObject(),["FileSwaps"]=new JsonObject(),["Manipulations"]=new JsonArray()};
    public static JsonObject New(string name,string identity)=>new()
    {
        ["FileVersion"]=4,["Identifier"]=identity,["Name"]=name,["Author"]="Aetherform",["Version"]="1",
        ["AetherformLayoutVersion"]=Version,["DefaultData"]=EmptyData(),
        ["PageNames"]=new JsonObject{["0"]=Sizes,["1"]=Options},
        ["Groups"]=new JsonArray(new JsonObject{["Id"]=StableId("af-sizes-v2"),["Name"]=Sizes,["Type"]="Single",["Page"]=0,["Priority"]=0,["DefaultSettings"]=0,["Options"]=new JsonArray()})
    };
    public static JsonObject SizeGroup(JsonObject meta)=>meta["Groups"]!.AsArray().OfType<JsonObject>().Single(g=>g["Name"]?.GetValue<string>()==Sizes);
    public static bool HasSize(JsonObject meta,string size,string shape,string revision,string? folder=null)
    {
        if(meta["AetherformLayoutVersion"]?.GetValue<int>()!=Version)return false;
        return SizeGroup(meta)["Options"]!.AsArray().OfType<JsonObject>().Any(o=>o["Name"]?.GetValue<string>()==size&&
            o["AetherformShape"]?.GetValue<string>()==shape&&o["AetherformRevision"]?.GetValue<string>()==revision&&
            (folder==null||o["Files"] is JsonObject files&&files.Count>0&&files.All(p=>File.Exists(Path.Combine(folder,p.Value!.GetValue<string>())))));
    }
    public static bool HasSize(JsonElement meta,string size,string shape,string revision,string? folder=null)=>HasSize(JsonNode.Parse(meta.GetRawText())!.AsObject(),size,shape,revision,folder);
    public static Dictionary<string,List<string>> SourceSettings(JsonObject meta)=>meta["AetherformSourceSettings"]?.Deserialize<Dictionary<string,List<string>>>()??[];
    public static Dictionary<string,List<string>> SourceSettings(JsonElement meta)=>SourceSettings(JsonNode.Parse(meta.GetRawText())!.AsObject());
    public static bool ModelChoices(JsonNode? node)
    {
        if(node is JsonObject obj)
        {
            if(new[]{"Files","FileSwaps"}.Any(key=>obj[key] is JsonObject files&&files.Any(p=>p.Key.EndsWith(".mdl",StringComparison.OrdinalIgnoreCase))))return true;
            return obj.Any(p=>ModelChoices(p.Value));
        }
        return node is JsonArray arr&&arr.Any(ModelChoices);
    }
    public static bool AddSize(JsonObject meta,string size,JsonObject payload,string shape,string revision)
    {
        var group=SizeGroup(meta);var choices=group["Options"]!.AsArray();
        int index=choices.Select((o,i)=>(o,i)).Where(x=>x.o?["Name"]?.GetValue<string>()==size).Select(x=>x.i).DefaultIfEmpty(-1).Single();
        // Independent model redirects cannot express a size/variant cross product.
        // Do not silently publish a small custom mesh over a large size.
        if(index<0&&RealSizes(meta)>0&&meta["Groups"]!.AsArray().OfType<JsonObject>().Where(g=>g!=group)
            .Any(ModelChoices))
            throw new InvalidDataException("Model-changing custom choices require size-combination data before publishing another size.");
        string before=meta.ToJsonString();var option=(JsonObject)payload.DeepClone();
        option["Name"]=size;option["Id"]=StableId("af-size|"+size);option["AetherformShape"]=shape;option["AetherformRevision"]=revision;
        if(index<0){index=choices.Count;choices.Add(option);}else choices[index]=option;
        group["DefaultSettings"]=index;return before!=meta.ToJsonString();
    }
    public static void AddInstructionGroup(JsonObject meta,JsonObject supplied)
    {
        var group=(JsonObject)supplied.DeepClone();
        if(group["Name"] is not JsonValue||group["Options"] is not JsonArray choices)throw new InvalidDataException("Invalid refit instruction option group");
        if(group["Name"]!.GetValue<string>()==Sizes)throw new InvalidDataException("Instruction options cannot replace Sizes");
        group["Page"]=1;group["Priority"]=Math.Max(1,group["Priority"]?.GetValue<int>()??1);
        group["AetherformInstructionGroup"]=true;
        foreach(var option in choices.OfType<JsonObject>())option["Name"]=Choice(option["Name"]!.GetValue<string>());
        if(choices.OfType<JsonObject>().Select(o=>o["Name"]!.GetValue<string>()).Distinct(StringComparer.Ordinal).Count()!=choices.Count)
            throw new InvalidDataException("Refit option choice names must be unique after AL prefix normalization");
        if(RealSizes(meta)>1&&ModelChoices(group))
            throw new InvalidDataException("Model-changing custom choices require size-combination data for a multi-size mod");
        var groups=meta["Groups"]!.AsArray();string name=group["Name"]!.GetValue<string>();
        int index=groups.Select((g,i)=>(g,i)).Where(x=>x.g?["Name"]?.GetValue<string>()==name).Select(x=>x.i).DefaultIfEmpty(-1).Single();
        if(index<0)groups.Add(group);else groups[index]=group;
    }
    public static void Write(string folder,JsonObject meta)
    {
        var groups=meta["Groups"]!.AsArray();
        if(groups.Count==0||groups[0]?["Name"]?.GetValue<string>()!=Sizes)throw new InvalidDataException("Sizes must be the first group");
        meta["PageNames"]=new JsonObject{["0"]=Sizes,["1"]=Options};meta["AetherformLayoutVersion"]=Version;
        Aether.IO.AtomicFile.WriteAllText(Path.Combine(folder,"meta.json"),meta.ToJsonString(Json));
    }
    // Resolve only the selected source appearance. Files, swaps and static
    // manipulations share the source priority/container ordering.
    public static JsonObject SelectedSource(string source,JsonObject original,Dictionary<string,List<string>> selected)
    {
        var defaults=StandaloneRefit.Defaults(original);foreach(var (name,value) in selected)defaults[name]=value;
        var data=EmptyData();var files=data["Files"]!.AsObject();
        var swaps=data["FileSwaps"]!.AsObject();var manipulations=data["Manipulations"]!.AsArray();var identifiers=new HashSet<string>();
        string Identifier(JsonNode? node)=>node switch
        {
            JsonObject obj=>"{"+string.Join(",",obj.OrderBy(p=>p.Key).Select(p=>p.Key+":"+Identifier(p.Value)))+"}",
            JsonArray arr=>"["+string.Join(",",arr.Select(Identifier))+"]",
            _=>node?.ToJsonString()??"null"
        };
        void RemoveEntry(JsonNode? node)
        {
            if(node is JsonObject obj){obj.Remove("Entry");foreach(var p in obj)RemoveEntry(p.Value);}
            else if(node is JsonArray arr)foreach(var item in arr)RemoveEntry(item);
        }
        void Add(JsonObject payload)
        {
            if(payload["Files"] is JsonObject f)foreach(var p in f)if(!files.ContainsKey(p.Key)&&!swaps.ContainsKey(p.Key))files[p.Key]=Path.GetFullPath(Path.Combine(source,p.Value!.GetValue<string>()));
            if(payload["FileSwaps"] is JsonObject s)foreach(var p in s)if(!swaps.ContainsKey(p.Key)&&!files.ContainsKey(p.Key))swaps[p.Key]=p.Value?.DeepClone();
            if(payload["Manipulations"] is JsonArray m)foreach(var item in m.OfType<JsonObject>())
            {
                var key=(JsonObject)item.DeepClone();RemoveEntry(key);
                if(identifiers.Add(Identifier(key)))manipulations.Add(item.DeepClone());
            }
        }
        foreach(var group in original["Groups"]!.AsArray().OfType<JsonObject>().Select((g,i)=>(g,i))
            .OrderByDescending(x=>x.g["Priority"]?.GetValue<int>()??0).ThenByDescending(x=>x.i).Select(x=>x.g))
        {
            string name=group["Name"]!.GetValue<string>();string kind=group["Type"]?.GetValue<string>()??"Single";
            var options=group["Options"]?.AsArray()??new JsonArray();var active=defaults.GetValueOrDefault(name)??[];
            if(kind=="Imc")
            {
                // A frozen IMC group retains attribute-only/all-variant semantics
                // without exposing any of the source checkboxes.
                continue;
            }
            if(group["Containers"] is JsonArray containers)
            {
                ulong mask=0;for(int i=0;i<options.Count&&i<64;i++)if(active.Contains(options[i]!["Name"]!.GetValue<string>()))mask|=1UL<<i;
                if(mask>=(ulong)containers.Count)throw new InvalidDataException("Source combining selection has no container");
                Add(containers[(int)mask]!.AsObject());
            }
            else foreach(var option in options.OfType<JsonObject>().Select((o,i)=>(o,i)).Where(x=>active.Contains(x.o["Name"]!.GetValue<string>()))
                .OrderByDescending(x=>x.o["Priority"]?.GetValue<int>()??0).ThenBy(x=>x.i).Select(x=>x.o))Add(option);
        }
        if(original["DefaultData"] is JsonObject baseData)Add(baseData);
        return data;
    }
    public static IEnumerable<JsonObject> FrozenImc(JsonObject original,Dictionary<string,List<string>> selected)
    {
        var defaults=StandaloneRefit.Defaults(original);foreach(var (key,value) in selected)defaults[key]=value;
        int index=0;
        foreach(var source in original["Groups"]!.AsArray().OfType<JsonObject>().Where(g=>g["Type"]?.GetValue<string>()=="Imc"))
        {
            var group=(JsonObject)source.DeepClone();var entry=group["DefaultEntry"]?.AsObject()??throw new InvalidDataException("Source IMC group has no base entry");
            uint mask=entry["AttributeMask"]?.GetValue<uint>()??0;
            foreach(var option in group["Options"]!.AsArray().OfType<JsonObject>())
                if(defaults.GetValueOrDefault(group["Name"]!.GetValue<string>())?.Contains(option["Name"]!.GetValue<string>())==true)mask|=option["AttributeMask"]!.GetValue<uint>();
            entry["AttributeMask"]=mask;group["Options"]=new JsonArray();group["DefaultSettings"]=0;
            group["Name"]="Source appearance "+(++index);group["Page"]=1;yield return group;
        }
    }
}
