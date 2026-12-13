using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Proteus.Services;

namespace Aetherform.Geometry;

public static partial class RefitModLayout
{
    // Used only on generated vanilla/family overlays, never on a source mod.
    public static bool NormalizeGenerated(JsonObject meta)
    {
        string before=meta.ToJsonString();var original=meta["Groups"] as JsonArray??new JsonArray();
        var candidates=new Dictionary<string,JsonObject>();string? chosen=null;
        foreach(var group in original.OfType<JsonObject>().Where(g=>g["Name"]?.GetValue<string>() is "Fit" or Sizes)
            .OrderBy(g=>g["Name"]?.GetValue<string>()==Sizes?1:0))
        {
            var entries=group["Options"]!.AsArray();int selected=group["DefaultSettings"]?.GetValue<int>()??0;
            for(int i=0;i<entries.Count;i++)
            {
                var option=entries[i]!.AsObject();string name=option["Name"]!.GetValue<string>();if(name=="Original")continue;
                string label;
                if(ShapeSize(name)||name.Contains(" | "))label=name;
                else
                {
                    var sizes=Regex.Matches(name,@"\b(XS|Small|Medium|Large)\b",RegexOptions.IgnoreCase);
                    if(sizes.Count<2)throw new InvalidDataException("Cannot identify both sizes in a generated fit: "+name);
                    label=Size(sizes[0].Value,sizes[1].Value,new[]{"Hip Dips","Soft Butt"}.Where(name.Contains));
                }
                var copy=(JsonObject)option.DeepClone();copy["Name"]=label;copy["Id"]=StableId("af-size|"+label);
                candidates[label]=copy;if(i==selected)chosen=label;
            }
        }
        if(meta["AetherformLayoutVersion"]?.GetValue<int>()!=Version&&original.Count>0)meta["AetherformPreviousLayout"]=new JsonObject{["Groups"]=original.DeepClone(),["PageNames"]=meta["PageNames"]?.DeepClone()};
        var sizeGroup=new JsonObject{["Id"]=StableId("af-sizes-v2"),["Name"]=Sizes,["Type"]="Single",["Page"]=0,["Priority"]=0,
            ["DefaultSettings"]=Math.Max(0,candidates.Keys.ToList().IndexOf(chosen??"")),["Options"]=new JsonArray(candidates.Values.Select(v=>(JsonNode)v).ToArray())};
        var other=original.OfType<JsonObject>().Where(g=>g["Name"]?.GetValue<string>() is not ("Fit" or Sizes)).Select(g=>(JsonObject)g.DeepClone()).ToArray();
        meta["Groups"]=new JsonArray(sizeGroup);
        foreach(var group in other)
        {
            if(group["Name"]?.GetValue<string>()=="Aetherform Custom Fits")group["Name"]="Custom fits";
            AddInstructionGroup(meta,group);
        }
        meta["PageNames"]=new JsonObject{["0"]=Sizes,["1"]=Options};meta["AetherformLayoutVersion"]=Version;
        return before!=meta.ToJsonString();
    }
    private static void MigrateRecord(string folder,JsonObject meta)
    {
        string path=Path.Combine(folder,SidecarDiscoveryService.SidecarSubdir,BodyRetargetWriter.RecordFile);if(!File.Exists(path))return;
        var record=JsonNode.Parse(File.ReadAllBytes(path))!.AsObject();if(record["Options"] is not JsonArray entries)return;
        var available=SizeGroup(meta)["Options"]!.AsArray().OfType<JsonObject>().ToArray();var kept=new JsonArray();var seen=new HashSet<string>();
        foreach(var entry in entries.OfType<JsonObject>())
        {
            var choice=available.FirstOrDefault(o=>o["Files"] is JsonObject files&&files[entry["GamePath"]!.GetValue<string>()]?.GetValue<string>()==entry["File"]?.GetValue<string>());
            if(choice==null)continue;string key=choice["Name"]!.GetValue<string>()+"|"+entry["GamePath"]!.GetValue<string>();if(!seen.Add(key))continue;
            var copy=(JsonObject)entry.DeepClone();copy["Group"]=Sizes;copy["Name"]=choice["Name"]!.GetValue<string>();kept.Add(copy);
        }
        record["Group"]=Sizes;record["Options"]=kept;
        Aether.IO.AtomicFile.WriteAllText(path,record.ToJsonString(new JsonSerializerOptions{WriteIndented=true}));
    }
    public static bool SaveVanilla(string folder,string output,string source,string slot,string body,string size,string preset,
        Dictionary<string,string> targets,string model,string shape,string revision)
    {
        string path=Path.Combine(folder,"meta.json");var meta=JsonNode.Parse(File.ReadAllBytes(path))!.AsObject();bool normalized=NormalizeGenerated(meta);
        if(normalized){Write(folder,meta);MigrateRecord(folder,meta);}
        if(HasSize(meta,size,shape,revision,folder))return normalized;
        var old=SizeGroup(meta)["Options"]!.AsArray().OfType<JsonObject>().FirstOrDefault(o=>o["Name"]?.GetValue<string>()==size);
        if(old?["AetherformAssetHashes"] is JsonObject hashes)foreach(var file in hashes)
            if(File.Exists(Path.Combine(folder,file.Key))&&Hash(File.ReadAllBytes(Path.Combine(folder,file.Key)))!=file.Value!.GetValue<string>())
                throw new IOException("The existing size contains a manually edited asset; it was preserved");
        if(old==null&&SizeGroup(meta)["Options"]!.AsArray().Count>0&&meta["Groups"]!.AsArray().OfType<JsonObject>().Where(g=>g["Name"]?.GetValue<string>()!=Sizes)
            .Any(ModelChoices))
            throw new IOException("Custom mesh choices need size-combination data before another size can be added");
        var stamps=SizeGroup(meta)["Options"]!.AsArray().OfType<JsonObject>().ToDictionary(o=>o["Name"]!.GetValue<string>(),o=>(JsonObject)o.DeepClone());
        // The existing writer retains Studio provenance and retarget sidecars.
        ushort race=ShapeSize(size)?size.Split(' ')[1] switch{"standard"=>(ushort)101,"highlander"=>(ushort)301,_=>(ushort)201}:(ushort)201;
        object? eqdp=output==source?null:RacialModelBake.Switch(output,race);
        var saved=BodyRetargetWriter.Save(folder,Sizes,output,body,"Vanilla body",[new(size,File.ReadAllBytes(model),preset)],
            manipulations:eqdp==null?null:[eqdp],auto:true,fromGame:true,provenance:new("::vanilla",$"c{race:D4}e0000"+slot+".mdl",targets));
        if(!saved.Ok)throw new IOException(saved.Message);
        meta=JsonNode.Parse(File.ReadAllBytes(path))!.AsObject();NormalizeGenerated(meta);
        // The Studio writer serializes its known option fields. Preserve our
        // provenance on every OTHER size when that group is rewritten.
        foreach(var row in SizeGroup(meta)["Options"]!.AsArray().OfType<JsonObject>())
            if(stamps.TryGetValue(row["Name"]!.GetValue<string>(),out var stamp))foreach(var field in stamp.Where(p=>p.Key.StartsWith("Aetherform",StringComparison.Ordinal)))row[field.Key]=field.Value?.DeepClone();
        var option=SizeGroup(meta)["Options"]!.AsArray().OfType<JsonObject>().Single(o=>o["Name"]?.GetValue<string>()==size);
        option["AetherformShape"]=shape;option["AetherformRevision"]=revision;
        SizeGroup(meta)["DefaultSettings"]=SizeGroup(meta)["Options"]!.AsArray().IndexOf(option);
        option["AetherformAssetHashes"]=new JsonObject(option["Files"]!.AsObject().Select(f=>f.Value!.GetValue<string>()).Distinct(StringComparer.OrdinalIgnoreCase).Select(file=>new KeyValuePair<string,JsonNode?>(file,JsonValue.Create(Hash(File.ReadAllBytes(Path.Combine(folder,file)))))));
        Write(folder,meta);MigrateRecord(folder,meta);return true;
    }
    public static bool SaveCustom(string folder,string gamePath,IReadOnlyList<CustomFitOptions.VanillaVariant> variants)
    {
        string path=Path.Combine(folder,"meta.json");var meta=JsonNode.Parse(File.ReadAllBytes(path))!.AsObject();string before=meta.ToJsonString();
        NormalizeGenerated(meta);var groups=meta["Groups"]!.AsArray();string id=StableId("af-custom|"+gamePath);
        if(variants.Count>0&&SizeGroup(meta)["Options"]!.AsArray().Count>1)throw new InvalidDataException("Custom mesh choices require size-combination data for this multi-size mod");
        var existing=groups.OfType<JsonObject>().FirstOrDefault(g=>g["Name"]?.GetValue<string>()=="Custom fits");
        if(variants.Count==0)
        {
            if(existing!=null)groups.Remove(existing);
        }
        else
        {
            var options=new JsonArray(new JsonObject{["Id"]=StableId(id+"automatic"),["Name"]="Automatic",["Files"]=new JsonObject()});
            foreach(var variant in variants)
            {
                byte[] bytes=File.ReadAllBytes(variant.File);string file="custom-fits/"+Hash(bytes)+".mdl";Directory.CreateDirectory(Path.Combine(folder,"custom-fits"));
                string target=Path.Combine(folder,file);Aether.IO.AtomicFile.Write(target,output=>output.Write(bytes),overwrite:false);
                options.Add(new JsonObject{["Id"]=StableId(id+variant.Id),["Name"]=variant.Name,["Files"]=new JsonObject{[gamePath]=file}});
            }
            AddInstructionGroup(meta,new JsonObject{["Id"]=id,["Name"]="Custom fits",["Type"]="Single",["DefaultSettings"]=0,["Options"]=options});
        }
        if(before==meta.ToJsonString())return false;Write(folder,meta);return true;
    }
}
