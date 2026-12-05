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
    File.WriteAllText(Path.Combine(backend,"analysis.json"),"{\"files\":{}}");
    File.WriteAllText(Path.Combine(backend,"pipeline.json"),"{}");
    string[] models=["c0201e6264_top","c0201e0824_dwn"];
    File.WriteAllText(Path.Combine(backend,"index.json"),JsonSerializer.Serialize(new{entries=models.Select(model=>new{model,sourceSha256=new string('a',64),analysis="analysis.json",pipeline="pipeline.json"})}));
    File.WriteAllText(Path.Combine(bundle,"runtime-refit.json"),JsonSerializer.Serialize(new{backendRoot="engine",python="python.exe",pythonPaths=Array.Empty<string>(),index="engine/index.json"}));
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
        if(entry.GetType().GetProperty("Registration")!.GetValue(entry)==null)throw new Exception("Analysis not registered: "+model);
    }
    if(warnings.Count!=0)throw new Exception(string.Join("; ",warnings));
    Console.WriteLine("In-memory plugin loads bundled settings and registers both analyses without config overrides or refit generation.");
}
finally{Directory.Delete(root,true);}
