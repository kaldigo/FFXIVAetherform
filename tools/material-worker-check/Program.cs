// Local end-to-end release check. Only local captures and a game install
// are required. No live Dalamud process or running client is modified.
using System.Diagnostics;
using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using System.Text.Json;

if(args.Length != 5) throw new ArgumentException("plugin-dir runtime-dir sqpack cases.json work-dir");
string plugin=Path.GetFullPath(args[0]),bundle=Path.GetFullPath(args[1]),root=Directory.CreateDirectory(args[4]).FullName;
string hooks=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),"XIVLauncher/addon/Hooks/dev");
AssemblyLoadContext.Default.Resolving+=(_,name)=>
{
    foreach (var dir in new[]{plugin,hooks})
    {
        string file=Path.Combine(dir,name.Name+".dll");
        if(File.Exists(file))return AssemblyLoadContext.Default.LoadFromAssemblyPath(file);
    }
    return null;
};
var settings=JsonDocument.Parse(File.ReadAllBytes(Path.Combine(bundle,"runtime-refit.json"))).RootElement.Deserialize<Dictionary<string,JsonElement>>()!;
foreach(string key in new[]{"backendRoot","python","pipeline"})
    settings[key]=JsonSerializer.SerializeToElement(Path.GetFullPath(Path.Combine(bundle,settings[key].GetString()!)));
File.WriteAllText(Path.Combine(root,"runtime-refit.json"),JsonSerializer.Serialize(settings));
var assembly=Assembly.LoadFrom(Path.Combine(plugin,"Aetherform.dll"));
var type=assembly.GetType("Aetherform.RuntimeRefitService",true)!;
var geometry=Assembly.LoadFrom(Path.Combine(plugin,"Proteus.Refit.dll"));
var selectType=geometry.GetType("Aetherform.Geometry.ShapeRefit",true)!;
var morphType=geometry.GetType("Aetherform.Geometry.BodyGeometryMorph",true)!;
var logType=Assembly.Load("Dalamud").GetType("Dalamud.Plugin.Services.IPluginLog",true)!;
var log=DispatchProxy.Create(logType,typeof(CheckLog));
const BindingFlags flags=BindingFlags.Instance|BindingFlags.Public|BindingFlags.NonPublic;
var game=new Lumina.GameData(args[2]);
var captures=JsonDocument.Parse(File.ReadAllBytes(args[3])).RootElement;
int failures=0;
foreach(var row in captures.EnumerateArray())
{
    string Value(string key)=>row.GetProperty(key).GetString()!;
    string layout=Value("layout"),model=Value("model"),slot=model[^4..],body=Value("body");
    int mask=row.GetProperty("mask").GetInt32();
    string name=Value("name");
    string folder=Directory.CreateDirectory(Path.Combine(root,name)).FullName;
    var warnings=new List<string>();
    void Warn(string w){Console.WriteLine(w);warnings.Add(w);}
    object[] Visibility(string path,string s)=>[new{variant=1,variantMask=mask}];
    using var service=(IDisposable)Activator.CreateInstance(type,flags,null,
        [root,(Action<string>)Warn,plugin,(Func<string,string,object[]>)Visibility],null)!;
    var entry=type.GetMethod("Get",flags)!.Invoke(service,[model+".mdl"])!;
    try
    {
        var morph=row.TryGetProperty("morph",out var m)?JsonSerializer.Deserialize(File.ReadAllBytes(m.GetString()!),morphType):null;
        var selection=Activator.CreateInstance(selectType,[layout,body,morph])!;
        foreach(string key in new[]{"BindingSource","HandSource","FootSource"})
            if(row.TryGetProperty(key,out var asset))selectType.GetProperty(key)!.SetValue(selection,asset.GetString());
        var expected=Value("expected");
        byte[] Read(string path)
        {
            if(expected=="fallback" && path.EndsWith("equipmentparameter.eqp"))throw new IOException("Injected V5 input failure");
            // This is the first native lookup after Python completes. Preserve
            // only the inputs to the independent movement check when requested.
            if (row.TryGetProperty("audit",out _) && path.EndsWith("/c0101e0000_top.mdl"))
            {
                var jobs=Directory.GetDirectories(Path.Combine(root,"runtime-refit-jobs"))
                    .Where(d=>File.Exists(Path.Combine(d,"output","result.json"))).ToArray();
                var active=jobs.Single();
                foreach (var file in new[]{"reference.npz","snapshot.json","input.json","broad/skin9.npz","generated/fit.npz",
                                         "output/result.json","request.json",model+".mdl"})
                {
                    var dst=Path.Combine(folder,"capture",file);
                    Directory.CreateDirectory(Path.GetDirectoryName(dst)!);
                    File.Copy(Path.Combine(active,file),dst,true);
                }
            }
            return game.GetFile(path)?.Data??throw new FileNotFoundException(path);
        }
        entry.GetType().GetProperty("Selection",flags)!.SetValue(entry,selection);
        entry.GetType().GetProperty("ReadGame",flags)!.SetValue(entry,(Func<string,byte[]>)Read);
        if(row.TryGetProperty("layers",out _))
        {
            void Save(string profile,byte[]? bytes)
            {
                File.WriteAllText(Path.Combine(folder,"layer.txt"),profile);
                if(bytes!=null)File.WriteAllBytes(Path.Combine(folder,"clearance.mdl"),bytes);
            }
            entry.GetType().GetProperty("SaveLayers",flags)!.SetValue(entry,(Action<string,byte[]?>)Save);
        }
        byte[]? Optional(string key)=>row.TryGetProperty(key,out var path)?File.ReadAllBytes(path.GetString()!):null;
        var originals=row.GetProperty("originals").Deserialize<Dictionary<string,string>>()!;
        var targets=row.GetProperty("targets").Deserialize<Dictionary<string,string>>()!;
        ushort race=row.GetProperty("race").GetUInt16();
        var stamp=Stopwatch.StartNew();
        var bytes=(byte[])type.GetMethod("Generate",flags)!.Invoke(service,[entry,model+".mdl",File.ReadAllBytes(Value("source")),
            slot,race,originals,targets,Array.Empty<string>(),Optional("deformer"),Optional("skeleton"),Path.Combine(root,"bindings"),
            null,log,layout,layout,CancellationToken.None])!;
        string result=Path.Combine(folder,model+".mdl");
        File.WriteAllBytes(result,bytes);
        var seconds=stamp.Elapsed.TotalSeconds;
        if(row.TryGetProperty("audit",out _))
            geometry.GetType("Aetherform.Geometry.RuntimeSource")!.GetMethod("Inspect")!
                .Invoke(null,[result,Path.Combine(folder,"readback"),null]);
        bool fallback=warnings.Any(s=>s.Contains("Retrying with V4"));
        string engine=fallback?"fallback":layout=="female"?"V5":"V4";
        if(engine!=expected || warnings.Count!=(fallback?1:0))throw new InvalidDataException("Unexpected solver route or additional warnings");
        string diagnostic=Path.Combine(root,"runtime-refit-diagnostics",model+(engine=="V5"?".v5":"")+".log");
        string transcript=File.ReadAllText(diagnostic);
        if(engine=="V5" && !transcript.Contains("V5 prepareWrite"))throw new Exception("No V5 completion receipt");
        File.Copy(diagnostic,Path.Combine(folder,"worker.log"),true);
        string hash=Convert.ToHexStringLower(SHA256.HashData(bytes));
        var report=new{name,seconds,hash,engine,warnings};
        File.WriteAllText(Path.Combine(folder,"result.json"),JsonSerializer.Serialize(report));
        Console.WriteLine($"{name} {engine} {seconds:F2}s {bytes.Length} bytes {hash[..12]}");
    }
    catch(Exception ex)
    {
        failures++;
        Console.WriteLine(name+" failed. "+ex.GetBaseException());
    }
}
game.Dispose();
return failures==0?0:1;

public class CheckLog:DispatchProxy
{
    protected override object? Invoke(MethodInfo? method,object?[]? args)
    {
        if(method!.Name is "Warning" or "Error" or "Fatal")Console.WriteLine(string.Join(" | ",args??[]));
        return method.ReturnType!=typeof(void)&&method.ReturnType.IsValueType?Activator.CreateInstance(method.ReturnType):null;
    }
}
