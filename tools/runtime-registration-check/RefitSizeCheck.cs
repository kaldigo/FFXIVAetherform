using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text.Json.Nodes;

internal static class RefitSizeCheck
{
    private const BindingFlags Instance=BindingFlags.Instance|BindingFlags.Public|BindingFlags.NonPublic;
    private const BindingFlags Static=BindingFlags.Static|BindingFlags.Public|BindingFlags.NonPublic;

    internal static void Run(Assembly plugin,object runtime,string root)
    {
        var geometry=Assembly.Load("Proteus.Refit");
        // Known equal geometry from the .4 release and its storage-only update.
        // A change to any remaining input must still invalidate installed sizes.
        var revisionType=geometry.GetType("Aetherform.Geometry.ResolverRevision",true)!;
        string Key(string value)=>(string)revisionType.GetMethod("ForGeometry",Static)!.Invoke(null,[value])!;
        const string geometryOnly="32cfa4fb2a7dcdc9d0f0d332a216ed869d50cb2a89cba037f6425892d346eaab";
        const string existing="a51ea699617da8b0da5cf63a518aeee1d649b248bc5cef001ac8d576edfe087c";
        string changed="0"+geometryOnly[1..];
        if(Key(geometryOnly)!=existing||Key(changed)!=changed)throw new Exception("Unsafe resolver cache migration");
        var selection=geometry.GetType("Aetherform.Geometry.ShapeRefit",true)!;
        var layout=geometry.GetType("Aetherform.Geometry.RefitModLayout",true)!;
        var type=plugin.GetType("Aetherform.EquipRefits",true)!;
        var fits=RuntimeHelpers.GetUninitializedObject(type);
        void Set(string name,object value)=>type.GetField(name,Instance)!.SetValue(fits,value);
        Set("runtime",runtime);
        Set("gameVersion","test");
        var classifications=type.GetField("classifications",Instance)!.FieldType;
        Set("classifications",Activator.CreateInstance(classifications,[Path.Combine(root,"config"),(Action<string>)(s=>throw new Exception(s))])!);
        var custom=type.GetField("customCurrent",Instance)!.FieldType.GetField("Empty",Static)!.GetValue(null)!;
        Set("customCurrent",custom);
        foreach(string field in new[]{"collectionSettings","winningFamilySources","organizedRefitMods","placements","layerFits","missingSizes"})
            Set(field,Activator.CreateInstance(type.GetField(field,Instance)!.FieldType)!);
        var ipc=(TestRefitIpc)DispatchProxy.Create(type.GetField("pi",Instance)!.FieldType,typeof(TestRefitIpc));
        Set("pi",ipc);
        int redraws=0;
        type.GetProperty("RequestRedraw",Instance)!.SetValue(fits,(Action)(()=>redraws++));
        var collection=Guid.NewGuid();
        object? Layout(string method,params object?[] args)=>layout.GetMethod(method,Static)!.Invoke(null,args);
        var sync=type.GetMethod("SyncOptions",Instance)!;
        bool Sync(string shape,string preset)=>(bool)sync.Invoke(fits,[root,collection,shape,preset,new HashSet<string>(ipc.Mods.Keys)])!;
        string body=Directory.CreateDirectory(Path.Combine(root,"body")).FullName;
        foreach(string slot in new[]{"_top","_dwn"})File.WriteAllText(Path.Combine(body,slot+".mdl"),slot);
        foreach(string kind in new[]{"female","standard","highlander"})
        {
            var fit=Activator.CreateInstance(selection,[kind,body,null])!;
            var (shape,preset)=((string,string))type.GetMethod("ShapeIdentity",Instance)!.Invoke(fits,[fit,"rig"])!;
            var size=(string)type.GetMethod("Option",Static)!.Invoke(null,[preset,shape,"_top","revision",false])!;
            if(size!=preset||!size.EndsWith(shape[..16],StringComparison.Ordinal))throw new Exception("Generated preset failed round trip: "+preset);
            if(kind=="female")
            {
                if(Sync(shape,preset))throw new Exception("Empty install triggered a redraw");
                foreach(string slot in new[]{"_top","_dwn","_glv","_sho"})
                {
                    string stem="c0201e0001"+slot,dir="AF Vanilla Fit "+stem;
                    string folder=Directory.CreateDirectory(Path.Combine(root,dir)).FullName;
                    string revision=(string)type.GetMethod("VanillaRevision",Instance)!.Invoke(fits,[stem])!;
                    var meta=(JsonObject)Layout("New",dir,Layout("StableId",dir))!;
                    var payload=(JsonObject)Layout("EmptyData")!;
                    payload["Files"]!["chara/equipment/e0001/model/"+stem+".mdl"]="fit.mdl";
                    File.WriteAllText(Path.Combine(folder,"fit.mdl"),slot);
                    Layout("AddSize",meta,"V4 female 1111111111111111",payload,"other",revision);
                    Layout("AddSize",meta,size,payload,shape,revision);
                    Layout("EnsureEmptySize",meta);
                    Layout("NormalizeGenerated",meta);
                    Layout("Write",folder,meta);
                    ipc.Mods.Add(dir,"V4 female 1111111111111111");
                }
                // A fresh collection must activate every slot once. No installed
                // size for a different shape may leak into the next selection.
                collection=Guid.NewGuid();
                void Expect(string digest,string key,string selected,int count)
                {
                    if(!Sync(digest,key)||ipc.Mods.Values.Any(s=>s!=selected)||redraws!=count)
                        throw new Exception("Wrong activation or redraw for "+key);
                    if(Sync(digest,key)||redraws!=count)throw new Exception("Repeated refit selection was not a no-op");
                }
                const string top="AF Vanilla Fit c0201e0001_top";
                var topFolder=Path.Combine(root,top);
                string manifest=Path.Combine(topFolder,"meta.json");
                string asset="aetherform/clearance/held.mdl";
                var topMeta=JsonNode.Parse(File.ReadAllBytes(manifest))!.AsObject();
                Directory.CreateDirectory(Path.Combine(topFolder,"aetherform","clearance"));
                var model=Path.Combine(topFolder,asset);
                File.WriteAllBytes(model,[1,2,3]);
                var hashes=new JsonObject{[asset]=Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData([1,2,3]))};
                ((JsonObject)Layout("SizeGroup",topMeta)!)["Options"]![0]!["AetherformAssetHashes"]=hashes;
                Layout("Write",topFolder,topMeta);
                var placements=type.GetField("placements",Instance)!.GetValue(fits)!;
                using(var busy=new FileStream(model,FileMode.Open,FileAccess.ReadWrite,FileShare.None))
                {
                    Expect(shape,preset,size,1);
                    if(ipc.Placed.ContainsKey(top)||ipc.Placed.Count!=3)throw new Exception("An unreadable model was placed or blocked other slots.");
                    busy.WriteByte(99);
                }
                // Expire only the retry delay. The normal cached selection must
                // perform a fresh scan without another reload or activation.
                placements.GetType().GetMethod("Defer",Instance)!.Invoke(placements,[root,top,Environment.TickCount64-5000]);
                if(Sync(shape,preset)||redraws!=1||ipc.Writes!=4||!ipc.Placed[top].StartsWith("Aetherform/Refits/",StringComparison.Ordinal))
                    throw new Exception("An edited clearance file was not protected after release.");
                if(Sync(shape,preset)||ipc.Placements!=4)throw new Exception("A completed placement was retried.");
                Console.WriteLine("Busy clearance model activated once, then classified as manual on a cached poll with no redraw.");
                var (other,key)=((string,string))type.GetMethod("ShapeIdentity",Instance)!.Invoke(fits,[fit,"other-rig"])!;
                Expect(other,key,"No fit",2);
                Expect(shape,preset,size,3);
                if(ipc.Writes!=12)throw new Exception("Unexpected number of Penumbra writes");
            }
            Console.WriteLine($"Resolved {kind} automatic refit preset {size}.");
        }
    }
}

// Stub only the Penumbra boundary. The plugin performs its own manifest reads,
// shape and item revision checks, option lookup and redraw batching.
public class TestRefitIpc:DispatchProxy
{
    public readonly Dictionary<string,string> Mods=[];
    public int Writes,Placements;
    public readonly Dictionary<string,string> Placed=[];
    private TestRefitIpc? owner;
    private string? label;
    protected override object? Invoke(MethodInfo? method,object?[]? args)
    {
        if(method!.Name=="GetIpcSubscriber")
        {
            var ipc=(TestRefitIpc)Create(method.ReturnType,typeof(TestRefitIpc));
            ipc.owner=this;ipc.label=(string)args![0]!;
            return ipc;
        }
        var state=owner!;
        switch(label)
        {
            case "Penumbra.GetModList":return state.Mods;
            case "Penumbra.SetModPath.V5":
                state.Placed[(string)args![0]!]=(string)args[2]!;
                state.Placements++;
                return 0;
            case "Penumbra.GetCurrentModSettingsWithTemp":
                Dictionary<string,List<string>> options=new(){["Sizes"]=[state.Mods[(string)args![1]!]]};
                (bool,int,Dictionary<string,List<string>>,bool,bool)? current=(true,0,options,false,false);
                return (0,current);
            case "Penumbra.TrySetModSetting.V5" when (string)args![3]! == "Sizes":
                state.Mods[(string)args[1]!]=(string)args[4]!;
                state.Writes++;
                return 0;
            default:throw new InvalidOperationException("Unexpected IPC: "+label+" "+method.Name);
        }
    }
}
