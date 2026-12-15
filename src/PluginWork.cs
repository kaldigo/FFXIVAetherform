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
    internal void Observe(string path)=>watched.TryAdd(path,Stamp(path));
    internal bool Changed(CancellationToken token)
    {
        bool changed=false;
        foreach(var (path,prior) in watched)
        {
            token.ThrowIfCancellationRequested();
            var next=Stamp(path);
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

internal sealed class RedrawQueue
{
    private readonly HashSet<Guid> pending=[];
    private readonly Dictionary<int,Guid> retry=[];
    private bool player;
    private long after;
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
