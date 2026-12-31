using System.Reflection;
using System.Runtime.Loader;
using System.Text.Json;

// No installed config, game files, Python execution or network required.
string plugin=Path.GetFullPath(args[0]),root=Path.Combine(Path.GetTempPath(),"af-registration-"+Guid.NewGuid().ToString("N"));
Directory.CreateDirectory(root);
try
{
    string config=Path.Combine(root,"config"),bundle=Path.Combine(root,"plugin"),backend=Path.Combine(bundle,"engine");
    Directory.CreateDirectory(config);Directory.CreateDirectory(backend);
    File.WriteAllText(Path.Combine(backend,"pipeline.json"),"{}");
    string[] models=["c0201e6264_top","c0201e9999_dwn","c0801e1234_glv","c1801e5678_sho"];
    File.WriteAllText(Path.Combine(bundle,"runtime-refit.json"),JsonSerializer.Serialize(new{backendRoot="engine",python="python.exe",pythonPaths=Array.Empty<string>(),pipeline="engine/pipeline.json"}));
    AssemblyLoadContext.Default.Resolving+=(_,name)=>
    {
        foreach(string dir in new[]{Path.GetDirectoryName(plugin)!,Environment.GetEnvironmentVariable("DALAMUD_HOME")??Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),"XIVLauncher/addon/Hooks/dev")})
        {string p=Path.Combine(dir,name.Name+".dll");if(File.Exists(p))return AssemblyLoadContext.Default.LoadFromAssemblyPath(p);}
        return null;
    };
    using var stream=File.OpenRead(plugin);var assembly=AssemblyLoadContext.Default.LoadFromStream(stream);
    if(assembly.Location.Length!=0)throw new Exception("Expected in-memory assembly");
    const BindingFlags flags=BindingFlags.Instance|BindingFlags.Public|BindingFlags.NonPublic;
    var type=assembly.GetType("Aetherform.RuntimeRefitService",true)!;var warnings=new List<string>();Action<string> warning=warnings.Add;
    using var service=(IDisposable)Activator.CreateInstance(type,flags,null,[config,warning,bundle],null)!;
    foreach(string model in models)
    {
        var entry=type.GetMethod("Get",flags)!.Invoke(service,[model+".mdl"])!;
        if((entry.GetType().GetProperty("Pipeline")!.GetValue(entry) as string)?.Length is not >0)throw new Exception("Incoming gear did not receive the generic runtime: "+model);
    }
    RefitSizeCheck.Run(assembly,service,root);
    if(warnings.Count!=0)throw new Exception(string.Join("; ",warnings));
    Console.WriteLine("In-memory plugin selects the generic runtime for unseen models, races and slots without an index or per-gear analysis files.");
}
finally{Directory.Delete(root,true);}
