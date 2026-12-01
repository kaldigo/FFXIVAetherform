using System.IO.Compression;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Aetherform;

string root=args.Length==1?Path.GetFullPath(args[0]):Path.Combine(Path.GetTempPath(),"af-bootstrap-"+Guid.NewGuid().ToString("N"));Directory.CreateDirectory(root);
string Hash(byte[] bytes)=>Convert.ToHexStringLower(SHA256.HashData(bytes));
byte[] Package(bool unsafePath=false)
{
    var files=new Dictionary<string,byte[]>{{"runtime-refit.json",Encoding.UTF8.GetBytes("{}")},{unsafePath?"../escape.txt":"engine/example.txt",Encoding.UTF8.GetBytes("verified")}};
    using var memory=new MemoryStream();using(var zip=new ZipArchive(memory,ZipArchiveMode.Create,true))
    {
        foreach(var (name,bytes) in files){using var stream=zip.CreateEntry(name).Open();stream.Write(bytes);}
        using var manifest=zip.CreateEntry("package-manifest.json").Open();manifest.Write(JsonSerializer.SerializeToUtf8Bytes(new{files=files.ToDictionary(p=>p.Key,p=>Hash(p.Value))}));
    }
    return memory.ToArray();
}
async Task Check(string name,byte[] archive,bool badHash,bool shouldSucceed)
{
    string folder=Path.Combine(root,name);Directory.CreateDirectory(folder);string settings=Path.Combine(folder,"runtime-refit.json"),sourceHash=new('b',64);
    File.WriteAllText(settings,JsonSerializer.Serialize(new{schema=1,package=new{version="0.4.0.38",url="https://github.com/kaldigo/FFXIVAetherform/releases/download/v0.4.0.38/AFRefitRuntime.zip",sha256=badHash?new string('a',64):Hash(archive),sources=new Dictionary<string,string>{{"c0201e0649_dwn",sourceHash}}}}));
    var handler=new BytesHandler(archive);var messages=new List<string>();using var bootstrap=new RuntimeBackendBootstrap(folder,messages.Add,()=>new HttpClient(handler));
    if(bootstrap.ReadySettings(settings)!=null||handler.Calls!=0)throw new Exception("Legacy-only startup downloaded the runtime");
    bootstrap.Request("c0201e0649_dwn",new string('c',64));bootstrap.ReadySettings(settings);
    if(handler.Calls!=0)throw new Exception("An unmatched source downloaded analysis data");
    bootstrap.Request("c0201e0649_dwn",sourceHash);string? ready=null;
    for(int i=0;i<300;i++){ready=bootstrap.ReadySettings(settings);if(ready!=null||messages.Any(m=>m.Contains("declined")))break;await Task.Delay(10);}
    if((ready!=null)!=shouldSucceed)throw new Exception("Unexpected bootstrap result for "+name);
    if(handler.Calls!=1)throw new Exception("Download count or retry backoff failed");
    if(Directory.GetFiles(folder,"escape.txt",SearchOption.AllDirectories).Length!=0)throw new Exception("Archive path escaped its directory");
    if(Directory.EnumerateDirectories(Path.Combine(folder,"refit-runtime"),"*.building-*").Any())throw new Exception("Partial extraction remains");
    if(shouldSucceed&&(!File.Exists(ready)||!File.Exists(Path.Combine(Path.GetDirectoryName(ready)!,".ready"))))throw new Exception("Verified runtime was not activated");
    Console.WriteLine(name+": passed");
}
await Check("verified-extraction",Package(),false,true);
await Check("checksum-rejected",Package(),true,false);
await Check("path-traversal-rejected",Package(true),false,false);
Console.WriteLine("On-demand source matching, verified activation, checksum/path rejection and cleanup passed.");

sealed class BytesHandler(byte[] bytes):HttpMessageHandler
{
    internal int Calls;
    protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request,CancellationToken token)
    {Calls++;return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK){Content=new ByteArrayContent(bytes)});}
}
