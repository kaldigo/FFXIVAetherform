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
string settingsRoot=Path.GetDirectoryName(Path.GetFullPath(args[1]))!;
string backend=Path.GetFullPath(Path.Combine(settingsRoot,settings.GetProperty("backendRoot").GetString()!));
if(!cancellation)
{
    var resolved=settings.Deserialize<Dictionary<string,JsonElement>>()!;
    foreach(string field in new[]{"backendRoot","python","index"})resolved[field]=JsonSerializer.SerializeToElement(Path.GetFullPath(Path.Combine(settingsRoot,settings.GetProperty(field).GetString()!)));
    resolved["pythonPaths"]=JsonSerializer.SerializeToElement(settings.GetProperty("pythonPaths").Deserialize<string[]>()!.Select(p=>Path.GetFullPath(Path.Combine(settingsRoot,p))).ToArray());
    File.WriteAllText(Path.Combine(folder,"runtime-refit.json"),JsonSerializer.Serialize(resolved));
}
string model=args.Length==5&&args[4].StartsWith("--model=")?args[4][8..]:"c0201e0818_top";
string gamePath=$"chara/equipment/e{model.Substring(6,4)}/model/{model}.mdl";
var index=JsonDocument.Parse(File.ReadAllBytes(Path.Combine(settingsRoot,settings.GetProperty("index").GetString()!))).RootElement;
var registration=index.GetProperty("entries").EnumerateArray().Single(e=>e.GetProperty("model").GetString()==model);
var pipeline=JsonDocument.Parse(File.ReadAllBytes(Path.Combine(backend,registration.GetProperty("pipeline").GetString()!))).RootElement;
var snapshot=JsonDocument.Parse(File.ReadAllBytes(Path.Combine(backend,pipeline.GetProperty("snapshot").GetString()!))).RootElement;
byte[] source=File.ReadAllBytes(Path.Combine(backend,snapshot.GetProperty("sourcePath").GetString()!));
var legacy=JsonDocument.Parse(File.ReadAllBytes(args[2])).RootElement;
var flags=BindingFlags.Instance|BindingFlags.Public|BindingFlags.NonPublic;
object service=Activator.CreateInstance(type,flags,null,[folder,(Action<string>)(s=>Console.WriteLine(s))],null)!;
object Entry(string model)=>type.GetMethod("Get",flags)!.Invoke(service,["chara/equipment/e0818/model/"+model+".mdl"])!;
object entry=Entry(model);
if(entry.GetType().GetProperty("Registration")!.GetValue(entry)==null)throw new Exception("Registered analysis was not captured");
if(Entry("c0201e0001_top").GetType().GetProperty("Registration")!.GetValue(Entry("c0201e0001_top"))!=null)throw new Exception("Unregistered gear selected analyzed path");
string revision=(string)entry.GetType().GetProperty("Revision")!.GetValue(entry)!;
var logType=Assembly.Load("Dalamud").GetType("Dalamud.Plugin.Services.IPluginLog",true)!;
object log=DispatchProxy.Create(logType,typeof(CheckLog));
var watch=System.Diagnostics.Stopwatch.StartNew();
if(File.Exists(Path.Combine(settingsRoot,"native","node.exe")))
    Environment.SetEnvironmentVariable("PATH",Path.Combine(settingsRoot,"native")+Path.PathSeparator+Environment.GetFolderPath(Environment.SpecialFolder.System));
using var stop=new CancellationTokenSource();if(cancellation)stop.CancelAfter(1500);
byte[] result;
try{result=(byte[])type.GetMethod("Generate",flags)!.Invoke(service,[entry,gamePath,source,model.EndsWith("_dwn")?"_dwn":"_top",(ushort)201,
    legacy.GetProperty("originals").Deserialize<Dictionary<string,string>>()!,legacy.GetProperty("targets").Deserialize<Dictionary<string,string>>()!,legacy.TryGetProperty("legOptions",out var legOptions)?legOptions.Deserialize<string[]>()!:Array.Empty<string>(),null,null,Path.Combine(folder,"bindings"),null,log,legacy.TryGetProperty("chestOption",out var chestOption)?chestOption.GetString()!:"Small",legacy.TryGetProperty("legOption",out var legOption)?legOption.GetString()!:"Medium - B",stop.Token])!;}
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
