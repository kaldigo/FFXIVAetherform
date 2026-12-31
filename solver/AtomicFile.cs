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
    private static bool Transient(IOException ex)=>IsSharingViolation(ex)||(ex.HResult&0xffff) is 80 or 183;
    private static void Cleanup(string path)
    {try{File.Delete(path);}catch(IOException){}catch(UnauthorizedAccessException){}}
    internal static string Hash(string path)
    {using var file=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read|FileShare.Delete);return Convert.ToHexStringLower(SHA256.HashData(file));}
    private static bool Matches(string path,string expected)
    {
        try{return File.Exists(path)&&Hash(path).Equals(expected,StringComparison.OrdinalIgnoreCase);}
        catch(FileNotFoundException){return false;} // Another publisher won the name lookup.
    }
    // ReplaceFile may report ERROR_UNABLE_TO_REMOVE_REPLACED instead of
    // ERROR_SHARING_VIOLATION. In that case both names are still intact.
    internal static bool Retryable(IOException ex,string? staging)=>Transient(ex)||((ex.HResult&0xffff) is 2 or 1175 or 1176&&staging!=null&&File.Exists(staging));
    public static bool IsSharingViolation(IOException ex)=>(ex.HResult&0xffff) is 32 or 33;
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
    private static bool Coordinate(string path,Action action,bool wait=true)
    {
        var gate=Gate(path);
        if(!Monitor.TryEnter(gate,wait?Timeout.Infinite:0))return false;
        bool held=false;
        try
        {
            Diagnose(path,()=>
            {
                using var mutex=new Mutex(false,MutexName(path));
                try
                {
                    try{held=mutex.WaitOne(wait?500:0);}catch(AbandonedMutexException){held=true;}
                    if(held)action();
                    else if(wait)throw new IOException("Another process is still publishing this file.");
                }
                finally{if(held)mutex.ReleaseMutex();}
            });
            return held;
        }
        finally{Monitor.Exit(gate);}
    }

    // The preset UI can resume on a later framework tick. Take the rollback
    // snapshot under the same writer lock and never sleep on this path.
    public static bool TryExchange(string path,byte[] bytes,out byte[]? previous)
    {
        byte[]? snapshot=null;
        bool busy=false;
        bool entered=Coordinate(path,()=>
        {
            string? staging=null;
            try
            {
                try
                {
                    using var input=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read|FileShare.Delete);
                    snapshot=new byte[checked((int)input.Length)];
                    input.ReadExactly(snapshot);
                    if(snapshot.AsSpan().SequenceEqual(bytes))return;
                }
                catch(FileNotFoundException){ }
                catch(DirectoryNotFoundException){ }
                Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
                staging=Stage(path);
                File.WriteAllBytes(staging,bytes);
                if(snapshot==null)File.Move(staging,path);
                else
                {
                    try{File.Replace(staging,path,null);}
                    // Without a backup 1176 can leave only the staging name.
                    // Complete that rename before allowing a later retry.
                    catch(IOException ex)when((ex.HResult&0xffff)==1176 && !File.Exists(path) && File.Exists(staging))
                    {File.Move(staging,path);}
                }
            }
            catch(IOException ex)when(Retryable(ex,staging)){busy=true;}
            finally{if(staging!=null)Cleanup(staging);}
        },wait:false);
        previous=entered&&!busy?snapshot:null;
        return entered&&!busy;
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
