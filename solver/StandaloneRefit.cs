using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Aetherform.Geometry;

// Read source manifests losslessly; publish selected appearance through the
// shared Sizes/Options contract instead of cloning source option menus.
public static class StandaloneRefit
{
    public const string Prefix = "AF Standalone Fit ";
    public const string Folder = "Aetherform/Refits/YAB and Rue to Aetherform";
    public sealed record Model(string GamePath,string File,string Slot,ushort Race,Dictionary<string,List<string>> Settings);
    private static readonly Regex Equipment = new(@"^chara/equipment/e(?<set>\d{4})/model/c(?<race>\d{4})e\k<set>(?<slot>_top|_dwn|_glv|_sho)\.mdl$",RegexOptions.Compiled);
    private static readonly JsonSerializerOptions Json = new() { WriteIndented=true };
    private static string Hash(string value) => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(value)));
    public static string DirectoryName(string source,string shape,string revision) => Prefix+Hash(Path.GetFullPath(source))[..12];
    public static Guid Identity(string directory) => new(SHA256.HashData(Encoding.UTF8.GetBytes(directory)).AsSpan(0,16));

    public static JsonObject ReadManifest(string directory)
    {
        var meta=JsonNode.Parse(File.ReadAllBytes(Path.Combine(directory,"meta.json"))) as JsonObject
            ?? throw new InvalidDataException("Invalid source mod manifest.");
        if(meta["Groups"] is not JsonArray)
        {
            var groups=new JsonArray();
            foreach(string path in Directory.EnumerateFiles(directory,"group_*.json").Order(StringComparer.OrdinalIgnoreCase))
                groups.Add(JsonNode.Parse(File.ReadAllBytes(path)) ?? throw new InvalidDataException("Invalid group: "+path));
            meta["Groups"]=groups;
            string defaults=Path.Combine(directory,"default_mod.json");
            if(File.Exists(defaults)) meta["DefaultData"]=JsonNode.Parse(File.ReadAllBytes(defaults));
        }
        meta["FileVersion"]=4;
        // Penumbra v3 used Swaps; v4 uses FileSwaps. Page and PageNames
        // already belong to the manifest/group and must retain their values.
        foreach(var obj in Objects(meta).ToArray())
            if(obj["Swaps"] is JsonObject swaps)
            {
                if(obj["FileSwaps"]==null) obj["FileSwaps"]=swaps.DeepClone();
                obj.Remove("Swaps");
            }
        return meta;
    }

    private static IEnumerable<JsonObject> Objects(JsonNode? node)
    {
        if(node is JsonObject obj)
        {
            yield return obj;
            foreach(var child in obj.ToArray()) foreach(var nested in Objects(child.Value)) yield return nested;
        }
        else if(node is JsonArray array)
            foreach(var child in array) foreach(var nested in Objects(child)) yield return nested;
    }

    // Include every variant and asset, not just the equipped model or selection.
    public static string Revision(string directory)
    {
        var meta=ReadManifest(directory);
        var paths=Objects(meta).Where(o=>o["Files"] is JsonObject)
            .SelectMany(o=>((JsonObject)o["Files"]!).Select(p=>Path.GetFullPath(Path.Combine(directory,p.Value!.GetValue<string>()))))
            .Concat(Objects(meta).Where(o=>o["Image"] is JsonValue).Select(o=>Path.GetFullPath(Path.Combine(directory,o["Image"]!.GetValue<string>()))))
            .Concat(Directory.EnumerateFiles(directory,"*.json")).Distinct(StringComparer.OrdinalIgnoreCase).Order(StringComparer.OrdinalIgnoreCase);
        return Hash(string.Join('\n',paths.Select(p=>new FileInfo(p) is {Exists:true} f ? p+"|"+f.Length+"|"+f.LastWriteTimeUtc.Ticks : p+"|missing")));
    }

    public static bool IsSupported(string gamePath,out string slot,out ushort race)
    {
        var match=Equipment.Match(gamePath);
        slot=match.Groups["slot"].Value;
        race=match.Success ? ushort.Parse(match.Groups["race"].Value) : (ushort)0;
        return match.Success && match.Groups["set"].Value is not ("0000" or "9903") &&
            race is 201 or 401 or 601 or 801 or 1001 or 1401 or 1601 or 1801;
    }

    public static Dictionary<string,List<string>> Defaults(JsonObject manifest)
    {
        var result=new Dictionary<string,List<string>>();
        foreach(var group in ((JsonArray)manifest["Groups"]!).OfType<JsonObject>())
        {
            if(group["Name"] is not JsonValue name || group["Options"] is not JsonArray options) continue;
            ulong mask=group["DefaultSettings"]?.GetValue<ulong>() ?? 0;
            bool multi=group["Type"]?.GetValue<string>() is "Multi" or "Combining" or "Imc";
            result[name.GetValue<string>()]=options.Select((o,i)=>(o,i))
                .Where(p=>multi ? p.i<64 && (mask & (1UL<<p.i))!=0 : (ulong)p.i==mask)
                .Select(p=>p.o!["Name"]!.GetValue<string>()).ToList();
        }
        return result;
    }

    public static int ModelCount(string source) => Objects(ReadManifest(source))
        .Where(o=>o["Files"] is JsonObject).Sum(o=>((JsonObject)o["Files"]!).Count(p=>IsSupported(p.Key,out _,out _)));

    public static string[] GamePaths(string source)=>Objects(ReadManifest(source)).Where(o=>o["Files"] is JsonObject)
        .SelectMany(o=>((JsonObject)o["Files"]!).Select(p=>p.Key)).Where(p=>IsSupported(p,out _,out _)).Distinct().Order().ToArray();

    // Keep the original available until the new mod is configured and enabled.
    public static void Activate(Action configure,Action<bool> enabled,bool wasEnabled,
        IReadOnlyList<Action<bool>> superseded,Action<Exception>? recoveryFailure=null)
    {
        var attempted=new List<Action<bool>>();
        bool enabling=false;
        try
        {
            configure();
            enabling=true;enabled(true);
            foreach(var toggle in superseded) { attempted.Add(toggle);toggle(false); }
        }
        catch
        {
            foreach(var toggle in attempted.AsEnumerable().Reverse())
                try { toggle(true); } catch(Exception ex) { recoveryFailure?.Invoke(ex); }
            if(enabling) try { enabled(wasEnabled); } catch(Exception ex) { recoveryFailure?.Invoke(ex); }
            throw;
        }
    }

    public static void Build(string source,string destination,string shape,string revision,
        Dictionary<string,List<string>> selected,Func<Model,byte[]> convert,CancellationToken token=default,Action<JsonObject>? augment=null,string? size=null)
        => StandardStandalonePublisher.Build(source,destination,shape,revision,selected,convert,token,augment,
            size??throw new InvalidDataException("A standard standalone export requires its AF size label"));
}
