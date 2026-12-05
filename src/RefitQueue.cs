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
