using System.Diagnostics;
using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using System.Text.Json;
using System.Numerics;

bool verify=args.Length==2&&args[0]=="--verify-map";
bool analyzed=args.Length==2&&args[0]=="--write-analyzed";
bool bodiesOnly=args.Length==2&&args[0]=="--inspect-bodies";
if(args.Length!=1&&!verify&&!analyzed&&!bodiesOnly)throw new ArgumentException("Supply a job or a runtime bridge operation");
using var document=JsonDocument.Parse(File.ReadAllBytes(args[verify||analyzed||bodiesOnly?1:0]));var config=document.RootElement;
string library=Path.GetFullPath(config.GetProperty("library").GetString()!);
string dalamud=config.TryGetProperty("dalamudDirectory",out var hooks)?hooks.GetString()!:Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),"XIVLauncher/addon/Hooks/dev");
AssemblyLoadContext.Default.Resolving+=(_,name)=>
{
    foreach(var root in new[]{library,dalamud})
    {
        string path=Path.Combine(root,name.Name+".dll");
        if(File.Exists(path))return AssemblyLoadContext.Default.LoadFromAssemblyPath(path);
    }
    return null;
};
var assembly=Assembly.LoadFrom(Path.Combine(library,"Proteus.Refit.dll"));
if(bodiesOnly){assembly.GetType("Aetherform.Geometry.AnalyzedWriter",true)!.GetMethod("InspectBodies")!.Invoke(null,[args[1]]);return;}
if(analyzed)
{
    assembly.GetType("Aetherform.Geometry.AnalyzedWriter",true)!.GetMethod("Write")!.Invoke(null,[args[1]]);
    Console.WriteLine("Analyzed native model written and read back.");return;
}
if(verify)
{
    var type=assembly.GetType("Aetherform.Geometry.NativeMorph",true)!;var flags=BindingFlags.Instance|BindingFlags.NonPublic;
    var constructor=type.GetConstructor(flags,null,[typeof(Dictionary<string,byte[]>),typeof(string),typeof(string)],null)!;
    var reports=new List<object>();
    foreach(var test in config.GetProperty("cases").EnumerateArray())
    {
        var bodies=test.GetProperty("targets").EnumerateObject().ToDictionary(p=>p.Name,p=>File.ReadAllBytes(p.Value.GetString()!));
        var instance=constructor.Invoke([bodies,test.GetProperty("chest").GetString()!,test.GetProperty("legs").GetString()!]);
        var skinMap=assembly.GetType("Aetherform.Geometry.VanillaAfWrap",true)!;
        skinMap.GetMethod("Get",BindingFlags.Static|BindingFlags.NonPublic)!.Invoke(null,[bodies]);
        var map=type.GetMethod("Map",flags)!.CreateDelegate<Func<Vector3,Vector3>>(instance);double max=0;int count=0;
        Vector3 Point(JsonElement a)=>new(a[0].GetSingle(),a[1].GetSingle(),a[2].GetSingle());
        foreach(var probe in test.GetProperty("probes").EnumerateArray())
        {
            var value=1000*map(Point(probe.GetProperty("sourceMm"))/1000);double error=Vector3.Distance(value,Point(probe.GetProperty("targetMm")));
            max=Math.Max(max,error);count++;
        }
        if(max>.01)throw new InvalidDataException($"Runtime map replay exceeds 0.01 mm: {max}");
        reports.Add(new{chest=test.GetProperty("chest").GetString(),legs=test.GetProperty("legs").GetString(),probes=count,maximumErrorMm=max,skinMapTopologyAndUvVerified=true});
    }
    File.WriteAllText(config.GetProperty("report").GetString()!,JsonSerializer.Serialize(reports,new JsonSerializerOptions{WriteIndented=true}));
    Console.WriteLine(JsonSerializer.Serialize(reports));return;
}
string source=Path.GetFullPath(config.GetProperty("source").GetString()!),output=Path.GetFullPath(config.GetProperty("output").GetString()!);
if(File.Exists(output))throw new IOException("Refit output already exists");
if(source.Equals(output,StringComparison.OrdinalIgnoreCase))throw new IOException("Output cannot replace the source");
string Hash(string path)=>Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(path)));
var solver=assembly.GetType("Aetherform.Geometry.GarmentFit",true)!.GetMethod("Generate")!;
var originals=config.GetProperty("originals").Deserialize<Dictionary<string,string>>()!;
var targets=config.GetProperty("targets").Deserialize<Dictionary<string,string>>()!;
var paths=originals.Values.Concat(targets.Values).Append(source).Append(assembly.Location).Distinct().ToDictionary(p=>p,Hash);
byte[]? OptionalBytes(string name)=>config.TryGetProperty(name,out var value)&&value.ValueKind==JsonValueKind.String?File.ReadAllBytes(value.GetString()!):null;
string Option(string name,string fallback)=>config.TryGetProperty(name,out var value)?value.GetString()!:fallback;
object? classification=null;
if(config.TryGetProperty("classification",out var entry)&&entry.ValueKind==JsonValueKind.String)
    classification=assembly.GetType("Aetherform.Geometry.GarmentClassification",true)!.GetMethod("Read")!.Invoke(null,[File.ReadAllBytes(entry.GetString()!),Option("model",Path.GetFileNameWithoutExtension(source))]);
var log=DispatchProxy.Create(solver.GetParameters().Single(p=>p.Name=="log").ParameterType,typeof(BridgeLog));
var stopwatch=Stopwatch.StartNew();
var result=(byte[])solver.Invoke(null,[File.ReadAllBytes(source),config.GetProperty("slot").GetString()!,(ushort)(config.TryGetProperty("race",out var race)?race.GetInt32():201),originals,targets,
    config.TryGetProperty("legOptions",out var legs)?legs.Deserialize<string[]>()!:Array.Empty<string>(),OptionalBytes("deformer"),OptionalBytes("skeleton"),
    config.GetProperty("bindings").GetString()!,classification,log,Option("chestOption","Small"),Option("legOption","Medium - B")])!;
foreach(var (path,sha) in paths)if(Hash(path)!=sha)throw new IOException("Refit input changed during generation: "+path);
string temporary=output+".tmp-"+Guid.NewGuid().ToString("N");
try{File.WriteAllBytes(temporary,result);File.Move(temporary,output,false);}finally{File.Delete(temporary);}
var report=new{status="exported-game-model",sourceSha256=paths[source],outputSha256=Hash(output),outputBytes=result.Length,wallSeconds=stopwatch.Elapsed.TotalSeconds,inputHashes=paths,
    movementMethod="Existing solver movement/physics conversion; new movement solver not selected",nativeReadBack="GarmentFit.Generate completed its model/material read-back checks",livePluginUpdated=false};
File.WriteAllText(config.GetProperty("report").GetString()!,JsonSerializer.Serialize(report,new JsonSerializerOptions{WriteIndented=true}));
Console.WriteLine(JsonSerializer.Serialize(report));

public class BridgeLog:DispatchProxy
{
    protected override object? Invoke(MethodInfo? method,object?[]? args)
    {
        if(method!.Name is "Warning" or "Error" or "Fatal")Console.WriteLine(method.Name+": "+string.Join(" | ",args?.Select(a=>a?.ToString())??[]));
        return method.ReturnType!=typeof(void)&&method.ReturnType.IsValueType?Activator.CreateInstance(method.ReturnType):null;
    }
}
