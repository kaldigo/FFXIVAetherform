namespace Aetherform;

// Keep each owner's layer until final resolution. Otherwise removing an
// integration also discards the body material hidden underneath it.
internal sealed class WardrobePreviewMap
{
    internal sealed record Redirect(string Path,int Priority,string Owner);
    private readonly Dictionary<string,Dictionary<string,Redirect>> layers=new(StringComparer.OrdinalIgnoreCase);
    internal void Add(string game,string path,int priority,string owner)
    {
        if(!layers.TryGetValue(owner,out var layer))layers[owner]=layer=new(StringComparer.OrdinalIgnoreCase);
        layer[game]=new(path,priority,owner);
    }
    internal void Set(string owner,int priority,IReadOnlyDictionary<string,string> paths)
    {
        Remove(owner);
        foreach(var (game,path) in paths)Add(game,path,priority,owner);
    }
    internal void Remove(string owner)=>layers.Remove(owner);
    internal Dictionary<string,Redirect> Resolve()
    {
        var result=new Dictionary<string,Redirect>(StringComparer.OrdinalIgnoreCase);
        foreach(var layer in layers.Values)foreach(var (game,next) in layer)
            if(!result.TryGetValue(game,out var old)||next.Priority>old.Priority)result[game]=next;
        return result;
    }
}
