using System.IO.Compression;
using System.Text.Json.Nodes;

namespace Aetherform;

// YAB 4.2.0 Yiggle hands and native nail IMC controls. Does not replace AF body meshes.
internal static class NailExtension
{
    internal static bool IsPresent(JsonObject meta)=>meta["AetherformNailRevision"]?.GetValue<int>()==1;
    internal static Dictionary<string,byte[]> Apply(JsonObject meta)
    {
        using var stream=typeof(NailExtension).Assembly.GetManifestResourceStream("Aetherform.nail-options.zip")!;
        using var zip=new ZipArchive(stream);using var reader=new StreamReader(zip.GetEntry("groups.json")!.Open());
        var source=JsonNode.Parse(reader.ReadToEnd())!.AsArray();var groups=meta["Groups"]!.AsArray();
        foreach(var node in source.OfType<JsonObject>())
        {
            string name=node["Name"]!.GetValue<string>();var existing=groups.OfType<JsonObject>().FirstOrDefault(g=>g["Name"]!.GetValue<string>()==name);
            if(existing!=null)
            {
                // Keep option order stable for an already extended body, including replacement-Off.
                if(name.StartsWith("Hands - ",StringComparison.Ordinal))foreach(var option in node["Options"]!.AsArray().OfType<JsonObject>())
                    if(!existing["Options"]!.AsArray().Any(o=>o!["Name"]!.GetValue<string>()==option["Name"]!.GetValue<string>()))existing["Options"]!.AsArray().Add(option.DeepClone());
                continue;
            }
            groups.Add(node.DeepClone());
        }
        meta["AetherformNailRevision"]=1;
        return zip.Entries.Where(e=>e.FullName!="groups.json").ToDictionary(e=>e.FullName,e=>{using var input=e.Open();using var bytes=new MemoryStream();input.CopyTo(bytes);return bytes.ToArray();});
    }
}
