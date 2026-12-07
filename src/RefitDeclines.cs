using System.Collections.Concurrent;

namespace Aetherform;

// Failed solves are suppressed until the inputs change or the user resets them.
// A cancelled worker cannot restore a decline after that reset.
internal sealed class RefitDeclines
{
    private readonly ConcurrentDictionary<string,long> entries=new();
    private long generation;
    internal long Generation=>Interlocked.Read(ref generation);
    internal bool Any=>entries.Any(p=>p.Value==Generation);
    internal bool Contains(string key)=>entries.TryGetValue(key,out var value)&&value==Generation;
    internal void Add(string key,long attemptGeneration)
    {
        if(attemptGeneration==Generation)entries[key]=attemptGeneration;
    }
    internal void Reset(){Interlocked.Increment(ref generation);entries.Clear();}
}
