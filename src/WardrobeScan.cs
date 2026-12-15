using System.Text;
using System.Text.Json.Nodes;
using Aetherform.Geometry;

namespace Aetherform;

internal sealed partial class WardrobeMetadataIndex
{
    private sealed record Entry(string Revision,JsonObject? Meta,string[] Paths);
    private readonly Dictionary<string,Entry> entries=new(StringComparer.OrdinalIgnoreCase);
    internal (Dictionary<string,JsonObject> Mods, Dictionary<string,string[]> Paths,string Revision)
        Scan(string root,IEnumerable<string> directories,CancellationToken token,Action<JsonObject> index)
    {
        var mods=new Dictionary<string,JsonObject>();
        var paths=new Dictionary<string,string[]>();
        var folders=new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var revisions=new StringBuilder(root);
        var seen=new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach(string directory in directories.Order(StringComparer.Ordinal))
        {
            token.ThrowIfCancellationRequested();
            string folder=Path.Combine(root,directory);
            if(!Directory.Exists(folder))continue;
            folders.Add(folder);
            string key=Revision(root,[directory],seen);
            revisions.Append(key);
            if(!entries.TryGetValue(folder,out var entry)||entry.Revision!=key)
            {
                try
                {
                    var meta=StandaloneRefit.ReadManifest(folder);
                    var candidates=WardrobePreviewMods.CandidatePaths(meta);
                    if(!directory.StartsWith("AF ",StringComparison.Ordinal)&&!meta.ToJsonString().Contains("[AL]",StringComparison.Ordinal))meta=null;
                    if(meta!=null)index(meta);
                    entries[folder]=entry=new(key,meta,candidates);
                }
                catch(Exception ex) when(ex is IOException or System.Text.Json.JsonException or UnauthorizedAccessException)
                {
                    // Retain the last valid entry and retry on the next scan.
                    revisions.Append("failed").Append(entry?.Revision);
                    if(entry==null)continue;
                }
            }
            if(entry.Meta!=null)mods[directory]=entry.Meta;
            paths[directory]=entry.Paths;
        }
        foreach(var path in entries.Keys.Where(p=>!folders.Contains(p)).ToArray())entries.Remove(path);
        foreach(var file in files.Keys.Where(p=>!seen.Contains(p)).ToArray())files.Remove(file);
        return(mods,paths,AppearanceAssets.Hash(Encoding.UTF8.GetBytes(revisions.ToString())));
    }
}
