using System.Security.Cryptography;
using System.Text;

namespace Aether.IO;

// Shared publication contract for plugin settings, caches and installed assets.
// A complete staging file lives beside its target; readers never see truncation.
public static class AtomicFile
{
    private static readonly object[] Gates=Enumerable.Range(0,64).Select(_=>new object()).ToArray();
    private static object Gate(string path)=>Gates[(uint)StringComparer.OrdinalIgnoreCase.GetHashCode(Path.GetFullPath(path))%Gates.Length];
    private static string Stage(string path)=>path+"."+Guid.NewGuid().ToString("N")+".tmp";
    private static bool Transient(IOException ex)=>(ex.HResult&0xffff) is 32 or 33 or 80 or 183;
    private static void Cleanup(string path)
    {try{File.Delete(path);}catch(IOException){}catch(UnauthorizedAccessException){}}
    private static string Hash(string path)
    {using var file=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read|FileShare.Delete);return Convert.ToHexStringLower(SHA256.HashData(file));}
    private static bool Matches(string path,string expected)
    {
        try{return File.Exists(path)&&Hash(path).Equals(expected,StringComparison.OrdinalIgnoreCase);}
        catch(FileNotFoundException){return false;} // Another publisher won the name lookup.
    }
    private static bool Retryable(IOException ex,string? staging)=>Transient(ex)||((ex.HResult&0xffff) is 2 or 1176&&staging!=null&&File.Exists(staging));
    private static void Diagnose(string path,Action action)
    {
        try{action();}
        catch(Exception ex)when(ex is IOException or UnauthorizedAccessException)
        {throw new IOException($"Could not publish file '{path}': {ex.Message}",ex);}
    }
    // Windows ReplaceFile can fail when two different plugin processes publish
    // the same target concurrently. Coordinate cooperating writers without a
    // persistent lock file; abandoned ownership is safe to recover after a crash.
    internal static string MutexName(string path)=>"Local\\Aether.FilePublication."+Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(Path.GetFullPath(path).ToUpperInvariant())));
    private static void Coordinate(string path,Action action)
    {
        lock(Gate(path))Diagnose(path,()=>
        {
            using var mutex=new Mutex(false,MutexName(path));
            bool held=false;
            try
            {
                try{held=mutex.WaitOne(500);}catch(AbandonedMutexException){held=true;}
                if(!held)throw new IOException("Another process is still publishing this file.");
                action();
            }
            finally{if(held)mutex.ReleaseMutex();}
        });
    }
    public static void WriteAllText(string path,string text,Encoding? encoding=null)=>WriteAllBytes(path,(encoding??new UTF8Encoding(false)).GetBytes(text));
    public static void WriteAllBytes(string path,byte[] bytes)=>Ensure(path,()=>bytes,Convert.ToHexStringLower(SHA256.HashData(bytes)));
    public static void Ensure(string path,Func<byte[]> create,string expectedHash)
    {
        Coordinate(path,()=>
        {
            string? staging=null;bool staged=false;
            try
            {
                for(int attempt=0;;attempt++)
                {
                    try
                    {
                        if(Matches(path,expectedHash))return;
                        if(!staged)
                        {
                            byte[] bytes=create();
                            if(!Convert.ToHexStringLower(SHA256.HashData(bytes)).Equals(expectedHash,StringComparison.OrdinalIgnoreCase))throw new InvalidDataException("Generated file checksum differs: "+path);
                            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
                            staging??=Stage(path);File.WriteAllBytes(staging,bytes);staged=true;
                        }
                        Replace(staging!,path);return;
                    }
                    catch(IOException ex)when(attempt<5&&Retryable(ex,staging)){Thread.Sleep(10<<attempt);}
                }
            }
            finally{if(staging!=null)Cleanup(staging);}
        });
    }
    // Streaming callers can finish large files without retaining them in memory.
    public static void Write(string path,Action<Stream> write,bool overwrite=true)
    {
        Coordinate(path,()=>
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
            string staging=Stage(path);
            try
            {
                using(var output=new FileStream(staging,FileMode.CreateNew,FileAccess.Write,FileShare.None))write(output);
                PublishCore(staging,path,overwrite);
            }
            finally{Cleanup(staging);}
        });
    }
    // Takes ownership of a complete, validated staging file; never of the target.
    public static void Publish(string staging,string path)
    {
        if(string.Equals(Path.GetFullPath(staging),Path.GetFullPath(path),StringComparison.OrdinalIgnoreCase))throw new ArgumentException("Staging file must differ from its target.");
        Coordinate(path,()=>{try{PublishCore(staging,path);}finally{Cleanup(staging);}});
    }
    private static void PublishCore(string staging,string path,bool overwrite=true)
    {
        string expected=Hash(staging);
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        for(int attempt=0;;attempt++)
        {
            try
            {
                if(File.Exists(path)&&(!overwrite||Matches(path,expected)))return;
                if(overwrite)Replace(staging,path);else File.Move(staging,path);return;
            }
            catch(IOException ex)when(attempt<5&&Retryable(ex,staging)){Thread.Sleep(10<<attempt);}
        }
    }
    private static void Replace(string staging,string path)
    {if(File.Exists(path))File.Replace(staging,path,null);else File.Move(staging,path);}
    public static void Copy(string source,string path,bool overwrite=true)
    {
        Coordinate(path,()=>
        {
            if(!overwrite&&File.Exists(path))return;
            Write(path,output=>{using var input=new FileStream(source,FileMode.Open,FileAccess.Read,FileShare.Read|FileShare.Delete);input.CopyTo(output);},overwrite);
        });
    }
    public static void Delete(string path)
    {
        Coordinate(path,()=>
        {
            for(int attempt=0;;attempt++)
                try{File.Delete(path);return;}
                catch(IOException ex)when(attempt<5&&Transient(ex)){Thread.Sleep(10<<attempt);}
        });
    }
}
