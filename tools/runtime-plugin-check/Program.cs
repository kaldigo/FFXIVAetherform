using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using System.Text.Json;

if(args.Length is not (4 or 5))throw new ArgumentException("plugin.dll settings.json legacy-settings.json output-folder [--cancel]");
bool cancellation=args.Length==5&&args[4]=="--cancel";
string plugin=Path.GetFullPath(args[0]),folder=Path.GetFullPath(args[3]);Directory.CreateDirectory(folder);
string hooks=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),"XIVLauncher/addon/Hooks/dev");
AssemblyLoadContext.Default.Resolving+=(_,name)=>
{
    foreach(string root in new[]{Path.GetDirectoryName(plugin)!,hooks})
    {
        string file=Path.Combine(root,name.Name+".dll");if(File.Exists(file))return AssemblyLoadContext.Default.LoadFromAssemblyPath(file);
    }
    return null;
};
var assembly=Assembly.LoadFrom(plugin);var type=assembly.GetType("Aetherform.RuntimeRefitService",true)!;
File.Copy(args[1],Path.Combine(folder,"runtime-refit.json"),true);
if(cancellation)
{
    var config=JsonSerializer.Deserialize<Dictionary<string,JsonElement>>(File.ReadAllBytes(args[1]))!;
    string fake=Path.Combine(folder,"cancellation-helper");Directory.CreateDirectory(fake);
    File.WriteAllText(Path.Combine(fake,"run_refit.py"),"import subprocess,sys,time,pathlib\np=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])\npathlib.Path('child.pid').write_text(str(p.pid))\ntime.sleep(60)\n");
    config["backendRoot"]=JsonSerializer.SerializeToElement(fake);
    File.WriteAllText(Path.Combine(folder,"runtime-refit.json"),JsonSerializer.Serialize(config));
}
var settings=JsonDocument.Parse(File.ReadAllBytes(args[1])).RootElement;
var index=JsonDocument.Parse(File.ReadAllBytes(settings.GetProperty("index").GetString()!)).RootElement;
var registration=index.GetProperty("entries").EnumerateArray().Single(e=>e.GetProperty("model").GetString()=="c0201e0818_top");
var pipeline=JsonDocument.Parse(File.ReadAllBytes(registration.GetProperty("pipeline").GetString()!)).RootElement;
var snapshot=JsonDocument.Parse(File.ReadAllBytes(pipeline.GetProperty("snapshot").GetString()!)).RootElement;
byte[] source=File.ReadAllBytes(snapshot.GetProperty("sourcePath").GetString()!);
var legacy=JsonDocument.Parse(File.ReadAllBytes(args[2])).RootElement;
var flags=BindingFlags.Instance|BindingFlags.Public|BindingFlags.NonPublic;
object service=Activator.CreateInstance(type,flags,null,[folder,(Action<string>)(s=>Console.WriteLine(s))],null)!;
object Entry(string model)=>type.GetMethod("Get",flags)!.Invoke(service,["chara/equipment/e0818/model/"+model+".mdl"])!;
object entry=Entry("c0201e0818_top");
if(entry.GetType().GetProperty("Registration")!.GetValue(entry)==null)throw new Exception("Registered analysis was not captured");
if(Entry("c0201e0001_top").GetType().GetProperty("Registration")!.GetValue(Entry("c0201e0001_top"))!=null)throw new Exception("Unregistered gear selected analyzed path");
string revision=(string)entry.GetType().GetProperty("Revision")!.GetValue(entry)!;
var logType=Assembly.Load("Dalamud").GetType("Dalamud.Plugin.Services.IPluginLog",true)!;
object log=DispatchProxy.Create(logType,typeof(CheckLog));
var watch=System.Diagnostics.Stopwatch.StartNew();
using var stop=new CancellationTokenSource();if(cancellation)stop.CancelAfter(1500);
byte[] result;
try{result=(byte[])type.GetMethod("Generate",flags)!.Invoke(service,[entry,"chara/equipment/e0818/model/c0201e0818_top.mdl",source,"_top",(ushort)201,
    legacy.GetProperty("originals").Deserialize<Dictionary<string,string>>()!,legacy.GetProperty("targets").Deserialize<Dictionary<string,string>>()!,Array.Empty<string>(),null,null,Path.Combine(folder,"bindings"),null,log,"Small","Medium - B",stop.Token])!;}
catch(TargetInvocationException ex) when(cancellation&&ex.InnerException is OperationCanceledException)
{
    int child=int.Parse(File.ReadAllText(Path.Combine(folder,"cancellation-helper","child.pid")));bool alive;
    try{using var process=System.Diagnostics.Process.GetProcessById(child);alive=!process.WaitForExit(5000);}catch(ArgumentException){alive=false;}
    if(alive)throw new Exception("Cancellation left the helper's child running");
    if(Directory.GetDirectories(Path.Combine(folder,"runtime-refit-jobs")).Length!=0)throw new Exception("Cancelled job intermediates remain");
    File.WriteAllText(Path.Combine(folder,"report.json"),JsonSerializer.Serialize(new{status="cancellation-checked",childKilled=true,intermediatesRemoved=true}));
    Console.WriteLine("Cancellation killed helper and child; job intermediates removed.");return;
}
if(cancellation)throw new Exception("Cancellation did not interrupt generation");
if(result.Length==0)throw new Exception("Empty game model");
if(Directory.GetDirectories(Path.Combine(folder,"runtime-refit-jobs")).Length!=0)throw new Exception("Intermediate runtime job was not removed");
File.WriteAllBytes(Path.Combine(folder,"fit.mdl"),result);
File.WriteAllText(Path.Combine(folder,"report.json"),JsonSerializer.Serialize(new{status="plugin-worker-native-output-checked",revision,wallSeconds=watch.Elapsed.TotalSeconds,outputBytes=result.Length,outputSha256=Convert.ToHexStringLower(SHA256.HashData(result)),unregisteredGearUsesFallback=true,intermediatesRemoved=true},new JsonSerializerOptions{WriteIndented=true}));
Console.WriteLine("Plugin worker produced "+result.Length+" native bytes; intermediate meshes removed.");

public class CheckLog:DispatchProxy
{
    protected override object? Invoke(MethodInfo? method,object?[]? args)
    {
        if(method!.Name is "Warning" or "Error" or "Fatal")throw new Exception("Unexpected fallback/log: "+string.Join(" | ",args?.Select(a=>a?.ToString())??[]));
        return method.ReturnType!=typeof(void)&&method.ReturnType.IsValueType?Activator.CreateInstance(method.ReturnType):null;
    }
}
