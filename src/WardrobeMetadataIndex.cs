using System.Security.Cryptography;
using System.Text;

namespace Aetherform;

// Writers may replace an unchanged manifest when responding to a collection event.
// Timestamps identify files to reread, not changes to the appearance itself.
internal sealed partial class WardrobeMetadataIndex
{
    private sealed record Cached(long Stamp,long Length,string Hash);
    private readonly Dictionary<string,Cached> files=new(StringComparer.OrdinalIgnoreCase);
    internal string Revision(string root,IEnumerable<string> directories)
    {
        var seen=new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var result=Revision(root,directories,seen);
        foreach(var path in files.Keys.Where(p=>!seen.Contains(p)).ToArray())files.Remove(path);
        return result;
    }
    private string Revision(string root,IEnumerable<string> directories,HashSet<string> seen)
    {
        var signature=new StringBuilder();
        foreach(string directory in directories.Order(StringComparer.Ordinal))
        {
            string folder=Path.Combine(root,directory);
            if(!Directory.Exists(folder))continue;
            signature.Append(directory).Append('\0');
            foreach(string file in new[]{Path.Combine(folder,"meta.json"),Path.Combine(folder,"default_mod.json")}
                .Concat(Directory.EnumerateFiles(folder,"group_*.json").Order(StringComparer.Ordinal)))
            {
                seen.Add(file);
                var info=new FileInfo(file);
                string hash="missing";
                if(info.Exists)
                {
                    if(!files.TryGetValue(file,out var cached)||cached.Stamp!=info.LastWriteTimeUtc.Ticks||cached.Length!=info.Length)
                        files[file]=cached=new(info.LastWriteTimeUtc.Ticks,info.Length,Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(file))));
                    hash=cached.Hash;
                }
                else files.Remove(file);
                signature.Append(Path.GetFileName(file)).Append('\0').Append(hash).Append('\0');
            }
        }
        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(signature.ToString())));
    }
}
