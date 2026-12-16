using System.Security.Cryptography;
using System.Text;

namespace Aetherform;

// Resolve on the collection thread; workers use this immutable resource set.
internal sealed class RefitRigResources
{
    private sealed record Resource(string Actual,byte[]? Bytes,string Hash);
    private sealed record Cached(long Stamp,long Length,Resource Resource);
    private readonly Dictionary<string,Cached> files=new(StringComparer.OrdinalIgnoreCase);
    internal static IEnumerable<string> Paths()
    {
        yield return "chara/xls/boneDeformer/human.pbd";
        for(int race=101;race<=1801;race+=100)
            yield return $"chara/human/c{race:D4}/skeleton/base/b0001/skl_c{race:D4}b0001.sklb";
    }
    internal sealed class Captured
    {
        private readonly IReadOnlyDictionary<string,Resource> resources;
        internal string Revision {get;}
        private Captured(IReadOnlyDictionary<string,Resource> resources)
        {
            this.resources=resources;
            string input=string.Join('|',resources.OrderBy(p=>p.Key,StringComparer.Ordinal).Select(p=>p.Key+"|"+(p.Value.Bytes==null?"game:"+p.Value.Actual.ToLowerInvariant():p.Value.Hash)));
            Revision=Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(input)));
        }
        internal byte[] Read(string gamePath,Func<string,byte[]> readGame)
        {
            if(!resources.TryGetValue(gamePath,out var resource))throw new InvalidDataException("Rig resource was not captured: "+gamePath);
            return resource.Bytes?.ToArray()??readGame(resource.Actual);
        }
        internal static Captured Create(Dictionary<string,(string Actual,byte[]? Bytes,string Hash)> values)
            =>new(values.ToDictionary(p=>p.Key,p=>new Resource(p.Value.Actual,p.Value.Bytes,p.Value.Hash),StringComparer.OrdinalIgnoreCase));
    }
    internal Captured Capture(Func<string,string> resolve,IEnumerable<string>? paths=null)
    {
        var result=new Dictionary<string,(string Actual,byte[]? Bytes,string Hash)>(StringComparer.OrdinalIgnoreCase);var used=new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach(string path in paths??Paths())
        {
            string actual=resolve(path);
            if(string.IsNullOrWhiteSpace(actual))throw new InvalidDataException("Penumbra could not resolve rig resource: "+path);
            if(!Path.IsPathFullyQualified(actual)){result[path]=(actual,null,"game");continue;}
            used.Add(actual);var info=new FileInfo(actual);
            if(!info.Exists)throw new FileNotFoundException("Resolved rig resource is missing",actual);
            if(!files.TryGetValue(actual,out var entry)||entry.Stamp!=info.LastWriteTimeUtc.Ticks||entry.Length!=info.Length)
            {
                var bytes=File.ReadAllBytes(actual);var check=new FileInfo(actual);
                if(check.Length!=info.Length||check.LastWriteTimeUtc!=info.LastWriteTimeUtc)throw new IOException("Rig resource changed while capturing: "+actual);
                var resource=new Resource(actual,bytes,Convert.ToHexStringLower(SHA256.HashData(bytes)));
                files[actual]=entry=new(info.LastWriteTimeUtc.Ticks,info.Length,resource);
            }
            result[path]=(actual,entry.Resource.Bytes,entry.Resource.Hash);
        }
        foreach(string unused in files.Keys.Where(p=>!used.Contains(p)).ToArray())files.Remove(unused);
        return Captured.Create(result);
    }
}
