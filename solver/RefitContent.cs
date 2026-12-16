using System.Collections.Concurrent;
using System.Security.Cryptography;

namespace Aetherform.Geometry;

// Locations and timestamps only control the in-memory read cache. They never
// become part of a persistent size, model or rig identity.
public static class RefitContent
{
    private sealed record Entry(long Length,long Modified,long Created,string Digest);
    private static readonly ConcurrentDictionary<string,Entry> Cache=new(StringComparer.OrdinalIgnoreCase);

    public static string Digest(string path)
    {
        var file=new FileInfo(path);
        if(!file.Exists)throw new FileNotFoundException("Missing refit input.",path);
        if(Cache.TryGetValue(file.FullName,out var old)&&old.Length==file.Length&&
            old.Modified==file.LastWriteTimeUtc.Ticks&&old.Created==file.CreationTimeUtc.Ticks)return old.Digest;
        using var stream=file.OpenRead();
        var hash=Convert.ToHexStringLower(SHA256.HashData(stream));
        var check=new FileInfo(file.FullName);
        if(!check.Exists||file.Length!=check.Length||file.LastWriteTimeUtc!=check.LastWriteTimeUtc||file.CreationTimeUtc!=check.CreationTimeUtc)
            throw new IOException("Refit input changed while reading: "+path);
        if(Cache.Count>8192)Cache.Clear();
        Cache[file.FullName]=new(file.Length,file.LastWriteTimeUtc.Ticks,file.CreationTimeUtc.Ticks,hash);
        return hash;
    }

    public static string Targets(IEnumerable<KeyValuePair<string,string>> files)
        =>string.Join("|",files.OrderBy(p=>p.Key,StringComparer.Ordinal).Select(p=>p.Key+"="+Digest(p.Value)));

    public static string Body(string folder)
        =>Targets(new[]{"_top.mdl","_dwn.mdl"}.ToDictionary(name=>name,name=>Path.Combine(folder,name)));
}
