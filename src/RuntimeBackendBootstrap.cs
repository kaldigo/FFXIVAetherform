using System.IO.Compression;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Aetherform;

// The optional solver runtime is a versioned, checksummed release asset. The
// established solver remains available while it downloads or when offline.
internal sealed class RuntimeBackendBootstrap(string config,Action<string> message,Func<HttpClient>? clientFactory=null) : IDisposable
{
    private readonly CancellationTokenSource stop=new();
    private Task<string?>? preparation;
    private string revision="";
    private long retryAfter;
    private Dictionary<string,string> knownSources=[];
    private bool requested;
    internal void Request(string model,string sourceHash)
    {
        if(knownSources.TryGetValue(model,out var expected)&&expected==sourceHash)Volatile.Write(ref requested,true);
    }
    public void Dispose(){stop.Cancel();stop.Dispose();}
    internal string? ReadySettings(string settings)
    {
        if(!File.Exists(settings))return settings;
        using var document=JsonDocument.Parse(File.ReadAllBytes(settings));
        if(!document.RootElement.TryGetProperty("package",out var package))return settings;
        if(package.TryGetProperty("sources",out var sources))knownSources=sources.Deserialize<Dictionary<string,string>>()!;
        string sha=package.GetProperty("sha256").GetString()!.ToLowerInvariant();
        string version=package.GetProperty("version").GetString()!;
        var uri=new Uri(package.GetProperty("url").GetString()!);
        if(!Regex.IsMatch(sha,@"\A[0-9a-f]{64}\z")||!Regex.IsMatch(version,@"\A[0-9]+(?:\.[0-9]+){3}\z")||uri.Scheme!="https"||uri.Host!="github.com")
            throw new InvalidDataException("Invalid refit runtime release descriptor");
        string root=Path.GetFullPath(Path.Combine(config,"refit-runtime",version));
        string ready=Path.Combine(root,".ready"),result=Path.Combine(root,"runtime-refit.json");
        if(File.Exists(ready)&&File.ReadAllText(ready)==sha&&File.Exists(result))return result;
        if(package.TryGetProperty("sources",out _)&&!Volatile.Read(ref requested))return null;
        string key=version+sha;
        if(revision!=key||(preparation is {IsCompletedSuccessfully:true}&&preparation.Result==null&&Environment.TickCount64>=retryAfter))
        {revision=key;retryAfter=Environment.TickCount64+300000;preparation=Prepare(uri,sha,root,stop.Token);}
        return preparation is {IsCompletedSuccessfully:true}?preparation.Result:null;
    }
    private async Task<string?> Prepare(Uri uri,string sha,string root,CancellationToken token)
    {
        string parent=Path.GetDirectoryName(root)!;Directory.CreateDirectory(parent);
        string stage=root+".building-"+Guid.NewGuid().ToString("N"),archive=stage+".zip";
        if(!Path.GetFullPath(stage).StartsWith(Path.GetFullPath(parent)+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))throw new IOException("Invalid runtime extraction directory");
        try
        {
            message("Preparing the versioned refit runtime; existing fitting remains available.");
            using var client=clientFactory?.Invoke()??new HttpClient{Timeout=TimeSpan.FromMinutes(15)};
            using(var response=await client.GetAsync(uri,HttpCompletionOption.ResponseHeadersRead,token))
            {
                response.EnsureSuccessStatusCode();
                await using var source=await response.Content.ReadAsStreamAsync(token);
                await using var target=File.Create(archive);var buffer=new byte[131072];long total=0;int n;
                while((n=await source.ReadAsync(buffer,token))>0){total+=n;if(total>1024L*1024*1024)throw new InvalidDataException("Refit runtime archive exceeds its limit");await target.WriteAsync(buffer.AsMemory(0,n),token);}
            }
            await using(var bytes=File.OpenRead(archive))
                if(Convert.ToHexStringLower(await SHA256.HashDataAsync(bytes,token))!=sha)throw new InvalidDataException("Refit runtime checksum mismatch");
            Directory.CreateDirectory(stage);long expanded=0;var names=new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            using(var zip=ZipFile.OpenRead(archive))foreach(var entry in zip.Entries)
            {
                token.ThrowIfCancellationRequested();string file=Path.GetFullPath(Path.Combine(stage,entry.FullName.Replace('/',Path.DirectorySeparatorChar)));
                if(!file.StartsWith(Path.GetFullPath(stage)+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase)||!names.Add(file)||((entry.ExternalAttributes>>16)&0xF000)==0xA000)
                    throw new InvalidDataException("Unsafe refit runtime archive entry");
                expanded+=entry.Length;if(expanded>2L*1024*1024*1024)throw new InvalidDataException("Refit runtime expanded size exceeds its limit");
                if(entry.FullName.EndsWith('/')){Directory.CreateDirectory(file);continue;}
                Directory.CreateDirectory(Path.GetDirectoryName(file)!);await using var input=entry.Open();await using var output=File.Create(file);await input.CopyToAsync(output,token);
            }
            using(var manifest=JsonDocument.Parse(await File.ReadAllBytesAsync(Path.Combine(stage,"package-manifest.json"),token)))
            foreach(var item in manifest.RootElement.GetProperty("files").EnumerateObject())
            {
                string file=Path.GetFullPath(Path.Combine(stage,item.Name));
                if(!file.StartsWith(Path.GetFullPath(stage)+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))throw new InvalidDataException("Runtime manifest path escaped its folder");
                await using var input=File.OpenRead(file);
                if(Convert.ToHexStringLower(await SHA256.HashDataAsync(input,token))!=item.Value.GetString())throw new InvalidDataException("Runtime payload failed its manifest hash: "+item.Name);
            }
            await File.WriteAllTextAsync(Path.Combine(stage,".ready"),sha,token);
            if(Directory.Exists(root))Directory.Move(root,root+".previous-"+Guid.NewGuid().ToString("N"));
            Directory.Move(stage,root);message("The new refit runtime is ready.");return Path.Combine(root,"runtime-refit.json");
        }
        catch(OperationCanceledException){return null;}
        catch(Exception ex){message("Refit runtime preparation declined; established fitting remains active: "+ex.Message);return null;}
        finally{File.Delete(archive);if(Directory.Exists(stage))Directory.Delete(stage,true);}
    }
}
