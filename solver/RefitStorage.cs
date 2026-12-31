using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Aether.IO;

namespace Aetherform.Geometry;

// Penumbra organisation and catalogue provenance. SourceBody names a topology
// family; body sizes/morphs continue to live in the Sizes options.
public static class RefitStorage
{
    public const string Manual = "manual";
    public const string Automatic = "automatic";
    public const string ManualFolder = "Aetherform/Refits";
    public const string AutomaticFolder = "Aetherform/AutoRefits";
    public static bool KindValid(string? kind) => kind is Manual or Automatic;
    public static bool BodyValid(string? body) => body != null &&
        (body.Length == 0 || Regex.IsMatch(body,@"\A[a-zA-Z0-9][a-zA-Z0-9 _+.-]{0,59}\z"));
    public static string Topology(string sourceKind,string? sourceBody = null)
    {
        if(!BodyValid(sourceBody ?? "") || sourceKind is not ("vanilla" or "family"))
            throw new InvalidDataException("Invalid refit source topology.");
        if(string.IsNullOrEmpty(sourceBody))return sourceKind=="vanilla"?"Vanilla":"YAB";
        if(sourceBody.Equals("Rue",StringComparison.OrdinalIgnoreCase) || sourceBody.Equals("YAB",StringComparison.OrdinalIgnoreCase))return "YAB";
        if(sourceBody.Equals("Vanilla",StringComparison.OrdinalIgnoreCase))return "Vanilla";
        return sourceBody;
    }
    public static string Folder(string fitKind,string sourceKind,string? sourceBody = null)
    {
        if(!KindValid(fitKind))throw new InvalidDataException("Invalid refit kind.");
        string topology=Topology(sourceKind,sourceBody);
        return fitKind==Manual?ManualFolder:AutomaticFolder+"/"+topology;
    }
    // An output containing authored/manual sizes must never migrate into the
    // disposable automatic folder when another size falls back to the solver.
    public static bool Stamp(JsonObject meta,string fitKind,string sourceKind,string? sourceBody = null)
    {
        string topology=Topology(sourceKind,sourceBody);
        if(!KindValid(fitKind))throw new InvalidDataException("Invalid refit kind.");
        if(meta["AetherformFitKind"]?.GetValue<string>()==Manual)fitKind=Manual;
        bool changed=meta["AetherformFitKind"]?.GetValue<string>()!=fitKind ||
            meta["AetherformSourceBody"]?.GetValue<string>()!=topology;
        meta["AetherformFitKind"]=fitKind;meta["AetherformSourceBody"]=topology;
        return changed;
    }
    internal static bool AssetChanged(string folder,string file,string expected)
    {
        try{return !AtomicFile.Hash(Path.Combine(folder,file)).Equals(expected,StringComparison.OrdinalIgnoreCase);}
        catch(FileNotFoundException){return false;}
        catch(DirectoryNotFoundException){return false;}
    }

    // An active writer is neither proof of a manual edit nor permission to
    // stamp a disposable fit. Defer folder placement until the scan succeeds.
    public static bool TryHasManualEdits(JsonObject meta,string folder,out bool edited)
    {
        try{edited=HasManualEdits(meta,folder);return true;}
        catch(IOException ex)when(AtomicFile.IsSharingViolation(ex)){edited=false;return false;}
    }

    public static bool HasManualEdits(JsonObject meta,string folder)
    {
        if(meta["Groups"] is not JsonArray groups)return false;
        return groups.OfType<JsonObject>().Where(g=>g["Name"]?.GetValue<string>()==RefitModLayout.Sizes)
            .SelectMany(g=>g["Options"]!.AsArray().OfType<JsonObject>())
            .Where(o=>o["AetherformAssetHashes"] is JsonObject)
            .SelectMany(o=>o["AetherformAssetHashes"]!.AsObject())
            .Select(p=>(File:p.Key,Hash:p.Value!.GetValue<string>()))
            .Distinct()
            .Any(p=>AssetChanged(folder,p.File,p.Hash));
    }
}
