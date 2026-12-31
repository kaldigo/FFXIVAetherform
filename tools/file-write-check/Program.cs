using Aether.IO;
using System.Text;
using System.Security.Cryptography;

if(args.Length==2&&args[0]=="--abandon")
{
    AtomicFile.Ensure(args[1],()=>{Environment.Exit(0);return [];},Convert.ToHexStringLower(SHA256.HashData(new byte[]{1})));
    return;
}

if(args.Length==3&&args[0]=="--writer")
{
    byte[] version=Enumerable.Repeat(byte.Parse(args[2]),65536).ToArray();
    for(int i=0;i<48;i++)AtomicFile.WriteAllBytes(args[1],version);
    return;
}

string root=Path.Combine(Path.GetTempPath(),"aether-file-write-"+Guid.NewGuid().ToString("N"));Directory.CreateDirectory(root);
int checks=0;
void Check(bool value,string message){if(!value)throw new Exception(message);checks++;}
string path=Path.Combine(root,"nested","state.json");byte[] first=Encoding.UTF8.GetBytes("{\"value\":1}"),second=Encoding.UTF8.GetBytes("{\"value\":2}");
try
{
    AtomicFile.WriteAllBytes(path,first);var written=File.GetLastWriteTimeUtc(path);
    using(var reader=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read))
    {
        AtomicFile.WriteAllBytes(path,first);
        Check(written==File.GetLastWriteTimeUtc(path),"Unchanged file was replaced under an active reader.");
    }
    using(var reader=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read|FileShare.Delete))
    {
        AtomicFile.WriteAllBytes(path,second);using var before=new MemoryStream();reader.CopyTo(before);
        Check(before.ToArray().SequenceEqual(first)&&File.ReadAllBytes(path).SequenceEqual(second),"Replacement corrupted an open reader or the new target.");
    }
    var cannotRemove=new IOException("Unable to remove the file to be replaced.",unchecked((int)0x80070497));
    Check(AtomicFile.Retryable(cannotRemove,path)&&!AtomicFile.Retryable(cannotRemove,path+".missing"),
        "Windows error 1175 must retry only while a complete staged file remains.");
    Check(!AtomicFile.Retryable(new IOException("Denied",unchecked((int)0x80070005)),path),"Access denial classified as contention.");
    string settings=Path.Combine(root,"AF","aetherform-settings.json");
    Check(AtomicFile.TryExchange(settings,first,out var previous)&&previous==null,"First preset publication failed.");
    foreach(var share in new[]{FileShare.Read,FileShare.None})
    {
        using(var reader=new FileStream(settings,FileMode.Open,FileAccess.Read,share))
        {
            if(share==FileShare.Read)Check(AtomicFile.TryExchange(settings,first,out previous)&&previous!.SequenceEqual(first),"Identical settings should not require replacement.");
            Check(!AtomicFile.TryExchange(settings,second,out previous)&&previous==null,"A locked preset was applied.");
        }
        Check(File.ReadAllBytes(settings).SequenceEqual(first),"A deferred apply damaged the old preset.");
        Check(AtomicFile.TryExchange(settings,second,out previous)&&previous!.SequenceEqual(first),"Resumed preset lost its rollback bytes.");
        AtomicFile.WriteAllBytes(settings,previous!);
    }
    using(var held=new ManualResetEventSlim())
    using(var releaseWriter=new ManualResetEventSlim())
    {
        var publisher=Task.Run(()=>
        {
            using var mutex=new Mutex(false,AtomicFile.MutexName(settings));
            mutex.WaitOne();
            try{held.Set();releaseWriter.Wait(5000);}finally{mutex.ReleaseMutex();}
        });
        try
        {
            Check(held.Wait(3000)&&!AtomicFile.TryExchange(settings,second,out previous),"Preset apply failed to defer to an active publisher.");
        }
        finally{releaseWriter.Set();publisher.GetAwaiter().GetResult();}
        Check(File.ReadAllBytes(settings).SequenceEqual(first),"A competing writer changed the active preset.");
    }
    foreach(var share in new[]{FileShare.Read,FileShare.None})
    {
        var reader=new FileStream(path,FileMode.Open,FileAccess.Read,share);
        var release=Task.Run(()=>{Thread.Sleep(60);reader.Dispose();});
        try{AtomicFile.WriteAllBytes(path,first);}finally{reader.Dispose();release.GetAwaiter().GetResult();}
        Check(File.ReadAllBytes(path).SequenceEqual(first),"Transient reader prevented successful replacement.");
        AtomicFile.WriteAllBytes(path,second);
    }
    using(var reader=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read))
    {
        bool failed=false;try{AtomicFile.WriteAllBytes(path,first);}catch(IOException ex){failed=ex.Message.Contains(path)&&ex.InnerException!=null;}
        Check(failed&&File.ReadAllBytes(path).SequenceEqual(second),"Persistent reader was hidden or damaged the existing file.");
    }
    File.SetAttributes(path,FileAttributes.ReadOnly);
    try
    {
        bool failed=false;try{AtomicFile.WriteAllBytes(path,first);}catch(IOException ex){failed=ex.Message.Contains(path)&&ex.InnerException is UnauthorizedAccessException;}
        Check(failed&&File.ReadAllBytes(path).SequenceEqual(second),"Access denial was hidden or lost its context.");
    }
    finally{File.SetAttributes(path,FileAttributes.Normal);}
    bool aborted=false;
    try{AtomicFile.Write(path,output=>{output.Write(first);throw new OperationCanceledException();});}catch(OperationCanceledException){aborted=true;}
    Check(aborted&&File.ReadAllBytes(path).SequenceEqual(second),"Interrupted streaming write damaged the published target.");
    string large=Path.Combine(root,"streamed.pmp");byte[] bytes=Enumerable.Range(0,512*1024).Select(i=>(byte)i).ToArray();
    AtomicFile.Write(large,output=>output.Write(bytes));
    string stage=large+".validated.part";File.WriteAllBytes(stage,first);AtomicFile.Publish(stage,large);
    Check(!File.Exists(stage)&&File.ReadAllBytes(large).SequenceEqual(first),"Validated staging file was not published/consumed.");
    bool refused=false;try{AtomicFile.Publish(large,large);}catch(ArgumentException){refused=true;}
    Check(refused&&File.ReadAllBytes(large).SequenceEqual(first),"Publishing a target over itself removed the target.");
    File.WriteAllBytes(stage,bytes);
    using(var reader=new FileStream(large,FileMode.Open,FileAccess.Read,FileShare.Read))
    {
        bool failed=false;try{AtomicFile.Publish(stage,large);}catch(IOException){failed=true;}
        Check(failed&&!File.Exists(stage)&&File.ReadAllBytes(large).SequenceEqual(first),"Failed publication leaked staging or damaged the previous file.");
    }
    string backup=Path.Combine(root,"migration.bak");AtomicFile.Copy(path,backup,overwrite:false);AtomicFile.WriteAllBytes(path,first);AtomicFile.Copy(path,backup,overwrite:false);
    Check(File.ReadAllBytes(backup).SequenceEqual(second),"Create-once backup replaced the original snapshot.");
    AtomicFile.Write(backup,output=>output.Write(first),overwrite:false);
    Check(File.ReadAllBytes(backup).SequenceEqual(second),"Create-once model replaced a manual edit.");
    // Readers must observe complete versions while different writers contend.
    string concurrent=Path.Combine(root,"concurrent.bin");byte[][] versions=Enumerable.Range(0,8).Select(i=>Enumerable.Repeat((byte)i,65536).ToArray()).ToArray();
    AtomicFile.WriteAllBytes(concurrent,versions[0]);using var stop=new CancellationTokenSource();using var started=new ManualResetEventSlim();
    int observations=0;
    var readerTask=Task.Run(()=>
    {
        started.Set();while(!stop.IsCancellationRequested)
        {
            // Windows may briefly reject a new name lookup during ReplaceFile;
            // already-open handles and successful opens must retain whole versions.
            try
            {
                using var input=new FileStream(concurrent,FileMode.Open,FileAccess.Read,FileShare.Read|FileShare.Delete);using var content=new MemoryStream();input.CopyTo(content);
                byte[] observed=content.ToArray();if(observed.Length!=65536||observed.Any(b=>b!=observed[0]))throw new Exception("Concurrent reader observed a partial/mixed file.");
                Interlocked.Increment(ref observations);
            }
            catch(FileNotFoundException) { }
            catch(IOException ex)when((ex.HResult&0xffff) is 32 or 33) { }
        }
    });
    started.Wait();try{Parallel.For(0,40,i=>AtomicFile.WriteAllBytes(concurrent,versions[i%versions.Length]));}finally{stop.Cancel();readerTask.GetAwaiter().GetResult();}
    Check(observations>0&&File.ReadAllBytes(concurrent).Length==65536,"Concurrent publication damaged its target.");
    System.Diagnostics.Process StartWorker(params string[] arguments)
    {
        var start=new System.Diagnostics.ProcessStartInfo(Environment.ProcessPath!){UseShellExecute=false,CreateNoWindow=true,RedirectStandardError=true};
        if(Path.GetFileNameWithoutExtension(Environment.ProcessPath!).Equals("dotnet",StringComparison.OrdinalIgnoreCase))start.ArgumentList.Add(System.Reflection.Assembly.GetExecutingAssembly().Location);
        foreach(string argument in arguments)start.ArgumentList.Add(argument);
        return System.Diagnostics.Process.Start(start)!;
    }
    using(var left=StartWorker("--writer",concurrent,"11"))using(var right=StartWorker("--writer",concurrent,"22"))
    {
        bool completed=left.WaitForExit(15000)&&right.WaitForExit(15000);
        if(!completed){if(!left.HasExited)left.Kill();if(!right.HasExited)right.Kill();throw new Exception("Concurrent process publication timed out.");}
        Check(left.ExitCode==0&&right.ExitCode==0,"Independent process writer failed: "+left.StandardError.ReadToEnd()+right.StandardError.ReadToEnd());
        byte[] final=File.ReadAllBytes(concurrent);Check(final.Length==65536&&final.All(b=>b==final[0]),"Independent process writers damaged their target.");
    }
    string abandoned=Path.Combine(root,"abandoned.bin");
    // Keep the kernel object alive after its owner exits without releasing it.
    using(var observer=new Mutex(false,AtomicFile.MutexName(abandoned)))
    using(var owner=StartWorker("--abandon",abandoned))
    {
        if(!owner.WaitForExit(15000)){owner.Kill();throw new Exception("Abandoned-writer process timed out.");}
        Check(owner.ExitCode==0,"Abandoned writer setup failed: "+owner.StandardError.ReadToEnd());
        AtomicFile.WriteAllBytes(abandoned,first);
        Check(File.ReadAllBytes(abandoned).SequenceEqual(first),"A crashed writer permanently blocked publication.");
    }
    string invalid=Path.Combine(root,"invalid.bin");bool rejected=false;
    try{AtomicFile.Ensure(invalid,()=>first,Convert.ToHexStringLower(SHA256.HashData(second)));}catch(InvalidDataException){rejected=true;}
    Check(rejected&&!File.Exists(invalid),"Checksum mismatch published an invalid asset.");
    string text=Path.Combine(root,"utf8.json");AtomicFile.WriteAllText(text,"Kitty ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â°ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¸ÃƒÆ’Ã¢â‚¬Â¦ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¸");
    Check(File.ReadAllBytes(text).SequenceEqual(new UTF8Encoding(false).GetBytes("Kitty ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â°ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¸ÃƒÆ’Ã¢â‚¬Â¦ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¸")),"Text encoding changed or acquired a BOM.");
    AtomicFile.Copy(backup,path);Check(File.ReadAllBytes(path).SequenceEqual(second),"Rollback copy did not restore the prior bytes.");
    AtomicFile.Delete(text);Check(!File.Exists(text),"Owned-file deletion failed.");
    Check(!Directory.EnumerateFiles(root,"*.tmp",SearchOption.AllDirectories).Any(),"A failed or concurrent write leaked a staging file.");
    Console.WriteLine($"Passed {checks} file publication checks: real Windows locks, unchanged readers, atomic replacement, streaming/cancellation, validated downloads, permanent denial diagnostics, concurrent readers/writers, preserved backups/manual edits and cleanup.");
}
finally
{
    string resolved=Path.GetFullPath(root),prefix=Path.GetFullPath(Path.GetTempPath())+"aether-file-write-";
    if(!resolved.StartsWith(prefix,StringComparison.OrdinalIgnoreCase))throw new Exception("Unexpected test directory.");
    Directory.Delete(resolved,true);
}
