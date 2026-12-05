using Dalamud.Plugin;
using System.Text.Json.Nodes;

namespace Aetherform;

// Temporary collections accept file/meta mods, not installed-mod settings.
internal sealed class WardrobePreviewMods
{
    private sealed record Redirect(string Path,int Priority,string Owner);
    private readonly IDalamudPluginInterface pi;
    private readonly Guid target;
    private readonly string root,tag;
    private readonly Dictionary<string,Redirect> files=new(StringComparer.OrdinalIgnoreCase);
    private readonly List<(string Tag,string Meta,int Priority)> metadata=[];
    internal int RedirectCount=>files.Count;
    internal WardrobePreviewMods(IDalamudPluginInterface plugin,Guid source,Guid owned,string modRoot,IEnumerable<string> candidates,
        IReadOnlyDictionary<string,int> priorities,string prefix)
    {
        WardrobeContract.RequirePreviewTarget(source,owned);
        pi=plugin;target=owned;root=Path.GetFullPath(modRoot)+Path.DirectorySeparatorChar;tag=prefix;
        var paths=candidates.ToHashSet(StringComparer.OrdinalIgnoreCase);
        var resources=pi.GetIpcSubscriber<ushort[],Dictionary<string,HashSet<string>>?[]>("Penumbra.GetGameObjectResourcePaths.V5");
        if(resources.HasFunction)
            foreach(var actor in resources.InvokeFunc([0]))if(actor!=null)foreach(var entry in actor.Values)paths.UnionWith(entry);
        foreach(var batch in paths.Chunk(4096))
        {
            var (code,resolved,_)=pi.GetIpcSubscriber<Guid,string[],string[],(int,string[],string[][])>("Penumbra.ResolvePaths").InvokeFunc(source,batch,[]);
            if(code!=0 || resolved.Length!=batch.Length)throw new InvalidDataException("Penumbra could not resolve the assigned collection's preview resources (code "+code+").");
            for(int i=0;i<batch.Length;i++)
            {
                if(resolved[i].Equals(batch[i],StringComparison.OrdinalIgnoreCase))continue;
                string owner="";int priority=int.MaxValue-1024;
                string normalized=Path.IsPathFullyQualified(resolved[i])?Path.GetFullPath(resolved[i]):resolved[i];
                if(normalized.StartsWith(root,StringComparison.OrdinalIgnoreCase))
                {
                    owner=normalized[root.Length..].Split([Path.DirectorySeparatorChar,Path.AltDirectorySeparatorChar])[0];
                    priority=priorities.GetValueOrDefault(owner,priority);
                }
                files[batch[i]]=new(resolved[i],priority,owner);
            }
        }
        string meta=pi.GetIpcSubscriber<int,string>("Penumbra.GetMetaManipulations.V5").InvokeFunc(0);
        if(meta.Length>0)metadata.Add(("source-meta",meta,int.MinValue));
    }
    internal void Set(string directory,int priority,ManagedBody.Resolved resolved)
    {
        Remove(directory);
        foreach(var (game,path) in resolved.Paths(Path.Combine(root,directory)))
            if(!files.TryGetValue(game,out var old) || priority>old.Priority || priority==old.Priority&&old.Owner.Equals(directory,StringComparison.OrdinalIgnoreCase))
                files[game]=new(path,priority,directory);
        string meta=resolved.Manipulations();if(meta.Length>0)metadata.Add(("mod-"+directory,meta,priority));
    }
    internal void Remove(string directory)
    {
        foreach(var key in files.Where(p=>p.Value.Owner.Equals(directory,StringComparison.OrdinalIgnoreCase)).Select(p=>p.Key).ToArray())files.Remove(key);
    }
    internal void Publish()
    {
        foreach(var group in files.GroupBy(p=>p.Value.Priority))
            Add("files-"+group.Key,group.ToDictionary(p=>p.Key,p=>p.Value.Path),"",group.Key);
        foreach(var meta in metadata)Add(meta.Tag,[],meta.Meta,meta.Priority);
    }
    private void Add(string suffix,Dictionary<string,string> redirects,string meta,int priority)
    {
        int code=pi.GetIpcSubscriber<string,Guid,Dictionary<string,string>,string,int,int>("Penumbra.AddTemporaryMod.V5").InvokeFunc(tag+" "+suffix,target,redirects,meta,priority);
        if(code is not (0 or 1))throw new InvalidDataException("Penumbra could not install preview resources (code "+code+").");
    }
    internal static string[] CandidatePaths(JsonNode? node)
    {
        var paths=new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        void Visit(JsonNode? value)
        {
            if(value is JsonObject obj)
            {
                foreach(var pair in obj)
                    if(pair.Key is "Files" or "FileSwaps" or "Swaps" && pair.Value is JsonObject entries)paths.UnionWith(entries.Select(p=>p.Key));
                    else Visit(pair.Value);
            }
            else if(value is JsonArray array)foreach(var child in array)Visit(child);
        }
        Visit(node);return paths.Order(StringComparer.OrdinalIgnoreCase).ToArray();
    }
}
