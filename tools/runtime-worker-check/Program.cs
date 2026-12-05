using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using System.Text.Json;

// Native end-to-end check. The runtime bundle contains no fixture/model index.
string plugin=Path.GetFullPath(args[0]),bundle=Path.GetFullPath(args[1]),source=Path.GetFullPath(args[2]),folder=Path.GetFullPath(args[4]);
Directory.CreateDirectory(folder);string hooks=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),"XIVLauncher/addon/Hooks/dev");
AssemblyLoadContext.Default.Resolving+=(_,name)=>
{
    foreach(string root in new[]{Path.GetDirectoryName(plugin)!,hooks}){string file=Path.Combine(root,name.Name+".dll");if(File.Exists(file))return AssemblyLoadContext.Default.LoadFromAssemblyPath(file);}return null;
};
var settings=JsonDocument.Parse(File.ReadAllBytes(Path.Combine(bundle,"runtime-refit.json"))).RootElement.Deserialize<Dictionary<string,JsonElement>>()!;
foreach(string key in new[]{"backendRoot","python","pipeline"})settings[key]=JsonSerializer.SerializeToElement(Path.GetFullPath(Path.Combine(bundle,settings[key].GetString()!)));
File.WriteAllText(Path.Combine(folder,"runtime-refit.json"),JsonSerializer.Serialize(settings));
if(File.Exists(Path.Combine(bundle,"engine/analysis-index.json")))throw new Exception("Gear index must not ship");
var assembly=Assembly.LoadFrom(plugin);var type=assembly.GetType("Aetherform.RuntimeRefitService",true)!;const BindingFlags flags=BindingFlags.Instance|BindingFlags.Public|BindingFlags.NonPublic;
using var service=(IDisposable)Activator.CreateInstance(type,flags,null,[folder,(Action<string>)(s=>throw new Exception(s)),Path.GetDirectoryName(plugin)!],null)!;
string model=Path.GetFileNameWithoutExtension(source);var entry=type.GetMethod("Get",flags)!.Invoke(service,[model+".mdl"]);
var legacy=JsonDocument.Parse(File.ReadAllBytes(args[3])).RootElement;
var logType=Assembly.Load("Dalamud").GetType("Dalamud.Plugin.Services.IPluginLog",true)!;object log=DispatchProxy.Create(logType,typeof(CheckLog));
var start=System.Diagnostics.Stopwatch.StartNew();
Environment.SetEnvironmentVariable("PATH",Path.Combine(bundle,"native")+Path.PathSeparator+Environment.GetFolderPath(Environment.SpecialFolder.System));
byte[]? Optional(string key)=>legacy.TryGetProperty(key,out var value)?File.ReadAllBytes(value.GetString()!):null;
ushort race=legacy.TryGetProperty("race",out var r)?r.GetUInt16():(ushort)201;
byte[] bytes;
try{bytes=(byte[])type.GetMethod("Generate",flags)!.Invoke(service,[entry,model+".mdl",File.ReadAllBytes(source),model.EndsWith("_dwn")||model.EndsWith("_sho")?model[^4..]:model.EndsWith("_glv")?"_glv":"_top",race,
    legacy.GetProperty("originals").Deserialize<Dictionary<string,string>>()!,legacy.GetProperty("targets").Deserialize<Dictionary<string,string>>()!,
    legacy.TryGetProperty("legOptions",out var options)?options.Deserialize<string[]>()!:Array.Empty<string>(),Optional("deformer"),Optional("skeleton"),Path.Combine(folder,"bindings"),null,log,
    legacy.GetProperty("chestOption").GetString()!,legacy.GetProperty("legOption").GetString()!,CancellationToken.None])!;}
catch(TargetInvocationException ex) when(args.Length==6&&args[5]=="--expect-failure")
{
    if(!ex.GetBaseException().Message.Contains("injected-source-analysis-failure"))throw;
    if(Directory.GetDirectories(Path.Combine(folder,"runtime-refit-jobs")).Length!=0)throw new Exception("Failed job retained intermediates");
    Console.WriteLine("Injected analysis failure surfaced to caller; no old-solver output and no retained job.");return;
}
if(args.Length==6&&args[5]=="--expect-failure")throw new Exception("Failed analysis returned a model instead of failing");
var diagnostic=File.ReadAllText(Path.Combine(folder,"runtime-refit-diagnostics",model+".log"));
if(!diagnostic.Contains("source-zones-neutral-1x")||!diagnostic.Contains("runtime-source-analysis"))throw new Exception("New analysis/native export not demonstrated");
if(Directory.GetDirectories(Path.Combine(folder,"runtime-refit-jobs")).Length!=0)throw new Exception("Temporary jobs retained");
File.WriteAllBytes(Path.Combine(folder,"fit.mdl"),bytes);
File.WriteAllText(Path.Combine(folder,"report.json"),JsonSerializer.Serialize(new{status="generic-runtime-native-output-checked",model,wallSeconds=start.Elapsed.TotalSeconds,outputBytes=bytes.Length,outputSha256=Convert.ToHexStringLower(SHA256.HashData(bytes)),perGearAssetsAvailable=false,oldSolverUsed=false},new JsonSerializerOptions{WriteIndented=true}));
Console.WriteLine("Generic analysis produced "+bytes.Length+" native bytes without per-gear assets or an old-solver fallback.");
public class CheckLog:DispatchProxy
{
    protected override object? Invoke(MethodInfo? method,object?[]? args)
    {
        if(method!.Name is "Warning" or "Error" or "Fatal")throw new Exception(string.Join(" | ",args?.Select(x=>x?.ToString())??[]));
        return method.ReturnType!=typeof(void)&&method.ReturnType.IsValueType?Activator.CreateInstance(method.ReturnType):null;
    }
}
