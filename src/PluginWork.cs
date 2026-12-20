namespace Aetherform;

// Superseded work remains owned until its completion, including on faults.
internal sealed class PluginWork
{
    private readonly object gate=new();
    private readonly HashSet<Task> pending=[];
    internal Task<T> Track<T>(Task<T> task)
    {
        lock(gate) pending.Add(task);
        _=task.ContinueWith(done=>{
            _=done.Exception;
            lock(gate) pending.Remove(done);
        },CancellationToken.None,TaskContinuationOptions.ExecuteSynchronously,TaskScheduler.Default);
        return task;
    }
    internal int Count { get { lock(gate)return pending.Count; } }
    internal Task Drain()
    {
        lock(gate)return Task.WhenAll(pending);
    }
}

// Stop new calls before the framework invalidates its services. Unload only
// waits for an in-flight read, never a whole material build or archive scan.
internal sealed class ServiceAccess
{
    private readonly object gate=new();
    private bool closed;
    internal T Read<T>(Func<T> read)
    {
        lock(gate)
        {
            if(closed)throw new OperationCanceledException();
            return read();
        }
    }
    internal void Close(){lock(gate)closed=true;}
}

internal static class Recovery
{
    internal static void Attempt(Action restore,Action<Exception> report)
    {
        try{restore();}catch(Exception ex){report(ex);}
    }
}

internal sealed class InputFiles
{
    private readonly System.Collections.Concurrent.ConcurrentDictionary<string,(long Length,long Time)> watched=new(StringComparer.OrdinalIgnoreCase);
    private static (long,long) Stamp(string path)
    {
        var file=new FileInfo(path);
        return file.Exists?(file.Length,file.LastWriteTimeUtc.Ticks):(-1,0);
    }
    internal bool Empty=>watched.IsEmpty;
    internal void WatchSaved(string path,long time)=>watched.TryAdd(path,(-2,time));
    internal void Observe(string path)=>watched.TryAdd(path,Stamp(path));
    internal bool Changed(CancellationToken token)
    {
        bool changed=false;
        foreach(var (path,prior) in watched)
        {
            token.ThrowIfCancellationRequested();
            var next=Stamp(path);
            if(prior.Length==-2&&next.Item2==prior.Time){watched.TryUpdate(path,next,prior);continue;}
            if(next!=prior){changed=true;watched[path]=next;}
        }
        return changed;
    }
    internal static string Signature(Dictionary<string,string> paths,CancellationToken token)
    {
        var signature=new System.Text.StringBuilder();
        foreach(var (game,path) in paths)
        {
            token.ThrowIfCancellationRequested();
            signature.Append(game).Append('\0').Append(path).Append('\0');
            if(Path.IsPathFullyQualified(path))signature.Append(Stamp(path));
        }
        return Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(signature.ToString())));
    }
}

internal static class ModSettings
{
    // Penumbra uses ignoreInheritance, ignoreTemporary, key.
    internal static T Read<T>(Guid id,string mod,bool persistent,Func<Guid,string,string,bool,bool,int,T> read)
        =>read(id,mod,"",false,persistent,0);
}

// Framework-thread only. Reserve zero for ordinary non-participating capture.
// A local redraw, reset or collection switch invalidates an in-flight capture.
internal sealed class SyncRevision
{
    private Guid? current;
    private long revision=1;
    private int settling;
    internal void Reset(){current=null;settling=0;revision++;}
    internal void Redrawn(){revision++;settling=2;}
    internal void Tick(){if(settling>0)settling--;}
    internal long Read(Guid collection,bool preparing)
    {
        if(current!=collection){current=collection;revision++;}
        return preparing||settling>0 ? -1 : revision;
    }
}

// Only existing local assets are candidates. No presets, peer-provided paths,
// executable tools, or instructions to generate a missing file cross this IPC.
internal static class SyncResources
{
    internal static string[] Roots(string config,string? catalogue)
    {
        var roots=new List<string>();
        if(catalogue!=null)roots.Add(catalogue);
        roots.Add(Path.Combine(config,"appearance","generated"));
        roots.Add(Path.Combine(config,"physics"));
        roots.Add(Path.Combine(config,"geometry-morphs"));
        roots.Add(Path.Combine(config,"refits","Vanilla","Aetherform"));
        roots.Add(Path.Combine(config,"refits","YAB-Rue","Aetherform"));
        roots.Add(Path.Combine(config,"shapes-103"));
        return roots.ToArray();
    }
}

internal sealed class RedrawQueue
{
    private readonly HashSet<Guid> pending=[];
    private readonly Dictionary<int,Guid> retry=[];
    private bool player;
    private long after;
    internal bool PendingForPlayer(Guid collection) =>
        player || pending.Contains(collection) || retry.TryGetValue(0,out var prior)&&prior==collection;
    internal void Clear(){pending.Clear();retry.Clear();player=false;after=0;}
    internal void Player(long now){if(!player){player=true;after=now+250;}}
    internal void Collections(IEnumerable<Guid> ids,long now)
    {
        int count=pending.Count;
        pending.UnionWith(ids);
        if(count==0&&pending.Count>0)after=now+250;
    }
    internal bool Due(long now)
    {
        if((!player&&pending.Count==0&&retry.Count==0)||now<after)return false;
        after=now+250;
        return true;
    }
    internal void Flush(IEnumerable<int> actors,Func<int,Guid?> collection,Func<Guid,bool> ready,Action<int> redraw)
    {
        var targets=pending.Where(ready).ToHashSet();
        if(targets.Count>0)
        {
            foreach(var index in actors)
                if(collection(index) is {} id&&targets.Contains(id))retry[index]=id;
            pending.ExceptWith(targets);
        }
        if(player&&collection(0) is {} local&&ready(local))
        {
            redraw(0);player=false;retry.Remove(0);
        }
        foreach(var (index,id) in retry.ToArray())
        {
            if(!ready(id))continue;
            if(collection(index)==id)redraw(index);
            retry.Remove(index);
        }
    }
}
