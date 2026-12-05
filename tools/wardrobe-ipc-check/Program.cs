using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using Aetherform;

string references=Environment.GetEnvironmentVariable("DALAMUD_HOME")??Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),"XIVLauncher/addon/Hooks/dev");
string pluginBuild=Path.GetFullPath("src/bin/Release/net10.0-windows");
AssemblyLoadContext.Default.Resolving+=(_,name)=>new[]{references,pluginBuild}.Select(root=>Path.Combine(root,name.Name+".dll")).Where(File.Exists).Select(path=>AssemblyLoadContext.Default.LoadFromAssemblyPath(path)).FirstOrDefault();
Run();
void Run()
{
    // This is the real installed Dalamud IPC converter, with a harmless fake provider.
    var type=typeof(Dalamud.Plugin.IDalamudPluginInterface).Assembly.GetType("Dalamud.Plugin.Ipc.Internal.CallGateChannel",true)!;
    var channel=Activator.CreateInstance(type,BindingFlags.Public|BindingFlags.NonPublic|BindingFlags.Instance,null,["Aetherform.Preview.Contract"],null)!;
    var id=Guid.NewGuid();int calls=0;
    type.GetProperty("Func",BindingFlags.Public|BindingFlags.NonPublic|BindingFlags.Instance)!.SetValue(channel,
        (Func<string,string,(Result,Guid)>)((_,_)=>{calls++;return (Result.Success,id);}));
    object Invoke(Type result)=>type.GetMethod("InvokeFunc",BindingFlags.Public|BindingFlags.NonPublic|BindingFlags.Instance)!.MakeGenericMethod(result).Invoke(channel,[new object[]{"Aetherform","Aetherloom.Preview test"}])!;
    var old=Invoke(typeof(object));
    if(old is ITuple)throw new Exception("The reproduction no longer matches the untyped return conversion.");
    var created=((int,Guid))Invoke(typeof((int,Guid)));
    string path=Path.Combine(Path.GetTempPath(),"aetherform-ipc-preview-"+Guid.NewGuid()+".json");
    try
    {
        var ledger=new WardrobePreviewLedger(path);ledger.Track(WardrobeContract.CreatedPreview(created));
        if(created.Item1!=0 || created.Item2!=id || calls!=2 || !new WardrobePreviewLedger(path).Owned.Contains(id))throw new Exception("The typed IPC response lost or failed to journal the actual returned collection ID.");
        ledger.Delete(id,_=>{});
        if(File.Exists(path))throw new Exception("Successful IPC cleanup left a journal.");
        if(!WardrobeContract.PreviewDeleted(2)||WardrobeContract.PreviewDeleted(21))throw new Exception("Missing temporary collections were not distinguished from cleanup failures.");
        bool rejected=false;try{WardrobeContract.CreatedPreview((21,Guid.Empty));}catch(InvalidDataException){rejected=true;}
        if(!rejected)throw new Exception("A failed creation response was accepted as a preview collection.");
        WardrobeContract.RequirePreviewTarget(id,Guid.NewGuid());
        foreach(var target in new[]{id,Guid.Empty})
        {
            bool refused=false;try{WardrobeContract.RequirePreviewTarget(id,target);}catch(InvalidDataException){refused=true;}
            if(!refused)throw new Exception("Preview settings could target a live or unowned collection.");
        }
        var assembly=AssemblyLoadContext.Default.LoadFromAssemblyPath(Path.Combine(pluginBuild,"Aetherform.dll"));
        var scan=assembly.GetType("Aetherform.WardrobePreviewMods",true)!.GetMethod("CandidatePaths",BindingFlags.Static|BindingFlags.NonPublic)!;
        var manifest=System.Text.Json.Nodes.JsonNode.Parse("""{"DefaultData":{"Files":{"chara/default.mdl":"default.mdl"}},"Groups":[{"Options":[{"Files":{"chara/unworn-a.mdl":"a.mdl"}},{"FileSwaps":{"chara/unworn-b.mdl":"chara/default.mdl"}}],"Containers":[{"Files":{"chara/combined.mdl":"combined.mdl"}}]}]}""");
        var paths=(string[])scan.Invoke(null,[manifest])!;
        if(paths.Length!=4 || !paths.Contains("chara/unworn-b.mdl") || !paths.Contains("chara/combined.mdl"))throw new Exception("The resource index omitted unworn options, swaps or combining containers.");
    }
    finally{File.Delete(path);File.Delete(path+".tmp");}
    Console.WriteLine($"Actual Dalamud IPC reproduced untyped {old.GetType().Name}; typed enum-to-int tuple preserved and journalled the collection ID. Cleanup/restart checks passed.");
}
enum Result { Success=0 }
