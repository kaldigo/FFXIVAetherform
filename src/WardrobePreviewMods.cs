using Dalamud.Plugin;
using System.Text.Json.Nodes;

namespace Aetherform;

// Temporary collections accept file/meta mods, not installed-mod settings.
internal sealed class WardrobePreviewMods
{
    private readonly IDalamudPluginInterface pi;
    private readonly Guid target;
    private readonly string root,tag;
    private readonly Func<IReadOnlyDictionary<string,string>,Dictionary<string,string>> publishable;
    private readonly WardrobePreviewMap files=new();
    private readonly List<(string Tag,string Meta,int Priority)> metadata=[];
    internal int RedirectCount=>files.Resolve().Count;
    internal IReadOnlyDictionary<string,string> ResolvedRedirects=>files.Resolve().ToDictionary(p=>p.Key,p=>p.Value.Path,StringComparer.OrdinalIgnoreCase);
    internal int WinningRedirects(string owner)=>files.Resolve().Count(p=>p.Value.Owner.Equals(owner,StringComparison.OrdinalIgnoreCase));
    internal WardrobePreviewMods(IDalamudPluginInterface plugin,Guid source,Guid owned,string modRoot,IEnumerable<string> candidates,
        IReadOnlyDictionary<string,int> priorities,string prefix,Func<IReadOnlyDictionary<string,string>,Dictionary<string,string>> publishable)
    {
        WardrobeContract.RequirePreviewTarget(source,owned);
        this.publishable=publishable;pi=plugin;target=owned;root=Path.GetFullPath(modRoot)+Path.DirectorySeparatorChar;tag=prefix;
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
                files.Add(batch[i],resolved[i],priority,owner);
            }
        }
        string meta=pi.GetIpcSubscriber<int,string>("Penumbra.GetMetaManipulations.V5").InvokeFunc(0);
        if(meta.Length>0)metadata.Add(("source-meta",meta,int.MinValue));
    }
    internal void Set(string directory,int priority,ManagedBody.Resolved resolved)
    {
        files.Set(directory,priority,resolved.Paths(Path.Combine(root,directory)));
        string meta=resolved.Manipulations();if(meta.Length>0)metadata.Add(("mod-"+directory,meta,priority));
    }
    internal void Remove(string directory)
    {
        files.Remove(directory);
    }
    internal sealed record Redirect(string Tag,Dictionary<string,string> Files,string Meta,int Priority);
    private readonly List<Redirect> published=[];
    internal Redirect[] Published=>published.ToArray();
    internal static void Replay(IDalamudPluginInterface pi,Guid source,Guid target,IEnumerable<Redirect> resources)
    {
        WardrobeContract.RequirePreviewTarget(source,target);
        var add=pi.GetIpcSubscriber<string,Guid,Dictionary<string,string>,string,int,int>("Penumbra.AddTemporaryMod.V5");
        foreach(var row in resources)
        {
            int code=add.InvokeFunc(row.Tag,target,new(row.Files),row.Meta,row.Priority);
            if(code is not (0 or 1))throw new InvalidDataException("Could not reapply preview resources (code "+code+").");
        }
    }
    internal void Publish()
    {
        foreach(var group in files.Resolve().GroupBy(p=>p.Value.Priority))
            Add("files-"+group.Key,group.ToDictionary(p=>p.Key,p=>p.Value.Path),"",group.Key);
        foreach(var meta in metadata)Add(meta.Tag,[],meta.Meta,meta.Priority);
    }
    private void Add(string suffix,Dictionary<string,string> redirects,string meta,int priority)
    {
        var row=new Redirect(tag+" "+suffix,publishable(redirects),meta,priority);
        int code=pi.GetIpcSubscriber<string,Guid,Dictionary<string,string>,string,int,int>("Penumbra.AddTemporaryMod.V5").InvokeFunc(row.Tag,target,row.Files,meta,priority);
        published.Add(row);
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
