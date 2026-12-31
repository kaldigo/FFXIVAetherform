namespace Aetherform;

internal sealed class RefitQueue
{
    internal sealed record Entry(string Key, string Name);
    internal sealed record View(Entry? Active, string Detail, Entry[] Waiting);
    private readonly object gate = new();
    private Entry? active;
    private string detail = "";
    private Entry[] waiting = [];
    internal View Snapshot { get { lock (gate) return new(active, detail, [..waiting]); } }
    internal void Set(IEnumerable<Entry> items) { lock (gate) { active = null; detail = ""; waiting = items.ToArray(); } }
    internal void Start(string key, string progress = "")
    {
        lock (gate)
        {
            active = waiting.FirstOrDefault(e => e.Key == key) ?? active;
            waiting = waiting.Where(e => e.Key != key).ToArray(); detail = progress;
        }
    }
    internal void Detail(string value) { lock (gate) detail = value; }
    internal void Clear() { lock (gate) { active = null; detail = ""; waiting = []; } }
}

// Only the Penumbra tree placement is pending. A retry must not regenerate,
// re-register, re-enable or redraw a fitted item.
internal sealed class RefitPlacements
{
    private readonly Dictionary<string,(string Root,string Directory,long Retry)> pending=new(StringComparer.OrdinalIgnoreCase);
    internal void Defer(string root,string directory,long now)=>pending[Path.Combine(root,directory)]=(root,directory,now+2000);
    internal bool Waiting(string folder)=>pending.ContainsKey(folder);
    internal void Complete(string folder)=>pending.Remove(folder);
    internal IEnumerable<string> Due(string root,IReadOnlyDictionary<string,string> mods,long now)
    {
        if(pending.Count==0)yield break;
        foreach(var (folder,(owner,directory,retry)) in pending.ToArray())
        {
            if(!owner.Equals(root,StringComparison.OrdinalIgnoreCase)||!mods.ContainsKey(directory))
            {
                pending.Remove(folder);
                continue;
            }
            if(now<retry)continue;
            pending.Remove(folder);
            yield return directory;
            yield break; // At most one deferred hash scan on a framework tick.
        }
    }
}
