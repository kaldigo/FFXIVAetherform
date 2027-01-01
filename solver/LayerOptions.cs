using System.Text.Json.Nodes;
using System.Security.Cryptography;

namespace Aetherform.Geometry;

public static class LayerOptions
{
    const string Profile="AetherformLayerProfile";
    const string Waist="AetherformLayerWaist";
    const string Hidden="hidden";
    public const string Suffix=" | Clearance";

    // The first line stays identical to the original profile cache. Only
    // a lower with a separate waistband or a top hiding one needs a second.
    public static string CacheProfile(LayerDrape.Result layers,bool hidesWaist)
    {
        var extra=hidesWaist ? Hidden : layers.CoveredWaist;
        return extra==null ? layers.Profile : layers.Profile+"\n"+extra;
    }

    public sealed record Equipment(string Profile,string? WaistData)
    {
        public bool NeedsClearance(Equipment lower)
        {
            var covered=lower.WaistData;
            bool useCovered=WaistData==Hidden && covered!=null && covered.Length==lower.Profile.Length;
            return LayerDrape.Needed(Profile,useCovered?covered:lower.Profile);
        }
    }

    public static string? Read(JsonObject meta,string size,string shape,string root) =>
        ForEquipment(meta,size,shape,root)?.Profile;

    public static Equipment? ForEquipment(JsonObject meta,string size,string shape,string root)
    {
        var row=RefitModLayout.SizeGroup(meta)["Options"]!.AsArray().OfType<JsonObject>()
            .FirstOrDefault(o=>o["Name"]?.GetValue<string>()==size&&o["AetherformShape"]?.GetValue<string>()==shape);
        if(row?[Profile] is not JsonValue value || !value.TryGetValue<string>(out var data) ||
            row["Files"] is not JsonObject files || files.Count==0 ||
            files.Any(p=>!File.Exists(Path.Combine(root,p.Value!.GetValue<string>()))))return null;
        string? waist=null;
        if(row[Waist] is JsonValue extra)extra.TryGetValue<string>(out waist);
        return new(data,waist);
    }

    public static bool HasAlternate(JsonObject meta,string size,string shape,string root)
    {
        if(Read(meta,size,shape,root)?.Length!=LayerDrape.AlternateProfileLength)return false;
        var options=RefitModLayout.SizeGroup(meta)["Options"]!.AsArray().OfType<JsonObject>();
        var row=options.Single(o=>o["Name"]!.GetValue<string>()==size);
        return options.Any(o=>o["Name"]?.GetValue<string>()==size+Suffix&&
            o["AetherformShape"]?.GetValue<string>()==shape&&
            o["AetherformRevision"]?.GetValue<string>()==row["AetherformRevision"]?.GetValue<string>()&&
            o["Files"] is JsonObject files&&files.Count>0&&files.All(p=>File.Exists(Path.Combine(root,p.Value!.GetValue<string>()))));
    }

    public static bool Publish(JsonObject meta,JsonObject row,string folder,string gamePath,string cached)
    {
        if(!File.Exists(cached+".profile"))return false;
        var fields=File.ReadAllText(cached+".profile").Split('\n',2);
        var profile=fields[0];
        string? waist=fields.Length==2?fields[1]:null;
        var options=RefitModLayout.SizeGroup(meta)["Options"]!.AsArray();
        string name=row["Name"]!.GetValue<string>()+Suffix;
        var old=options.OfType<JsonObject>().FirstOrDefault(o=>o["Name"]?.GetValue<string>()==name);
        bool changed=row[Profile]?.GetValue<string>()!=profile || row[Waist]?.GetValue<string>()!=waist;
        row[Profile]=profile;
        if(waist==null)row.Remove(Waist);else row[Waist]=waist;
        if(!File.Exists(cached+".clearance.mdl")||profile.Length!=LayerDrape.AlternateProfileLength)
        {
            if(old!=null)options.Remove(old);
            return changed||old!=null;
        }
        var bytes=File.ReadAllBytes(cached+".clearance.mdl");
        string hash=Convert.ToHexStringLower(SHA256.HashData(bytes));
        string file="aetherform/clearance/"+hash+".mdl";
        Directory.CreateDirectory(Path.Combine(folder,"aetherform","clearance"));
        // The name is derived from the bytes. Leave a prior publication
        // alone, including an in-use or hand-edited copy. Placement checks
        // the actual hash before classifying the mod.
        string target=Path.Combine(folder,file);
        if(!File.Exists(target))Aether.IO.AtomicFile.Write(target,stream=>stream.Write(bytes),overwrite:false);
        var option=row.DeepClone().AsObject();
        option.Remove(Profile);
        option.Remove(Waist);
        option["Name"]=name;
        option["Id"]=RefitModLayout.StableId("af-size|"+name);
        option["Files"]![gamePath]=file;
        option["AetherformAssetHashes"]=new JsonObject{[file]=hash};
        if(JsonNode.DeepEquals(old,option))return changed;
        if(old==null)options.Add(option);else options[options.IndexOf(old)]=option;
        return true;
    }
}
