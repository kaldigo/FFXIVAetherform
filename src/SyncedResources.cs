using System.Text.Json;

namespace Aetherform;

// Penumbra accepts absolute runtime paths, but sync clients index the mod tree.
// Publish our generated files from the installed body mod without changing their
// game paths, bytes or collection-specific temporary overrides.
internal sealed class SyncedResources
{
    internal const string FallbackDirectory = "Aetherform Appearance Resources";
    private const string Owner = "4f70d57f-11cf-4a71-9427-4feb3d9d4d3e";
    private readonly object gate = new();
    private readonly Dictionary<string, (long Size, long Written, string Target, long TargetWritten)> prepared = new(StringComparer.OrdinalIgnoreCase);

    internal Dictionary<string,string> Prepare(string modRoot,string? body,string configRoot,IReadOnlyDictionary<string,string> files)
    {
        if(!Path.IsPathFullyQualified(modRoot)||!Path.IsPathFullyQualified(configRoot))throw new InvalidDataException("Aetherform resource directories must be absolute.");
        string mods=Path.GetFullPath(modRoot).TrimEnd(Path.DirectorySeparatorChar)+Path.DirectorySeparatorChar;
        string config=Path.GetFullPath(configRoot).TrimEnd(Path.DirectorySeparatorChar)+Path.DirectorySeparatorChar;
        if(body!=null&&(Path.GetFileName(body)!=body||body is "." or ".."))throw new InvalidDataException("Invalid Aetherform mod directory.");
        string directory=Path.Combine(mods,body??FallbackDirectory);
        string destination=Path.Combine(directory,"aetherform","generated");
        var result=new Dictionary<string,string>(files.Count,StringComparer.OrdinalIgnoreCase);
        lock(gate)
        {
            bool destinationChecked=false;
            foreach(var (game,path) in files)
            {
                if(!Path.IsPathFullyQualified(path)){result[game]=path;continue;}
                string source=Path.GetFullPath(path);
                if(source.StartsWith(mods,StringComparison.OrdinalIgnoreCase)||!source.StartsWith(config,StringComparison.OrdinalIgnoreCase))
                {result[game]=path;continue;}
                if(!destinationChecked)
                {
                    if(body==null)EnsureFallback(directory);
                    else if(!File.Exists(Path.Combine(directory,"meta.json")))throw new DirectoryNotFoundException("The Aetherform Penumbra mod is unavailable.");
                    destinationChecked=true;
                }
                var info=new FileInfo(source);
                if(!info.Exists)throw new FileNotFoundException("Generated Aetherform resource is missing.",source);
                if(prepared.TryGetValue(source,out var prior)&&prior.Size==info.Length&&prior.Written==info.LastWriteTimeUtc.Ticks
                    &&prior.Target.StartsWith(destination+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase)
                    &&File.Exists(prior.Target)&&new FileInfo(prior.Target).Length==prior.Size&&File.GetLastWriteTimeUtc(prior.Target).Ticks==prior.TargetWritten)
                {result[game]=prior.Target;continue;}
                byte[] bytes=File.ReadAllBytes(source);string hash=AppearanceAssets.Hash(bytes);
                string target=Path.Combine(destination,hash+Path.GetExtension(source));
                AppearanceAssets.EnsureFile(target,bytes,hash);
                prepared[source]=(info.Length,info.LastWriteTimeUtc.Ticks,target,File.GetLastWriteTimeUtc(target).Ticks);
                result[game]=target;
            }
        }
        return result;
    }

    private static void EnsureFallback(string directory)
    {
        string metadata=Path.Combine(directory,"meta.json");
        if(File.Exists(metadata))
        {
            using var existing=JsonDocument.Parse(File.ReadAllBytes(metadata));
            if(!existing.RootElement.TryGetProperty("Identifier",out var id)||id.GetString()!=Owner)
                throw new InvalidDataException("The appearance-resource directory belongs to another mod.");
            return;
        }
        if(Directory.Exists(directory)&&Directory.EnumerateFileSystemEntries(directory).Any())
            throw new InvalidDataException("The appearance-resource directory is not empty.");
        byte[] bytes=JsonSerializer.SerializeToUtf8Bytes(new
        {
            FileVersion=4,Identifier=Owner,Name="Aetherform Appearance Resources",Author="kaldigo",Version="1.0",
            Description="Generated Aetherform appearance resources when the body mod is not installed.",
            DefaultData=new {Files=new Dictionary<string,string>(),FileSwaps=new Dictionary<string,string>(),Manipulations=Array.Empty<object>()},Groups=Array.Empty<object>()
        });
        AppearanceAssets.EnsureFile(metadata,bytes,AppearanceAssets.Hash(bytes));
    }
}
