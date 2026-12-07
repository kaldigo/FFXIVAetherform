namespace Aetherform;

public sealed partial class Plugin
{
    private SyncedResources? syncedResources;
    private Dictionary<string,string> PublishableFiles(IReadOnlyDictionary<string,string> files)
    {
        string root=pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc();
        string? installed=body;
        var mods=pi.GetIpcSubscriber<Dictionary<string,string>>("Penumbra.GetModList");
        if(installed==null)installed=mods.InvokeFunc().FirstOrDefault(p=>p.Value=="Aetherform"&&File.Exists(Path.Combine(root,p.Key,"meta.json"))).Key;
        var result=(syncedResources??=new()).Prepare(root,installed,pi.GetPluginConfigDirectory(),files);
        if(installed==null&&result.Values.Any(path=>Path.IsPathFullyQualified(path)&&path.StartsWith(Path.Combine(root,SyncedResources.FallbackDirectory)+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase)))
        {
            if(!mods.InvokeFunc().ContainsKey(SyncedResources.FallbackDirectory))
                Check(pi.GetIpcSubscriber<string,int>("Penumbra.AddMod.V5").InvokeFunc(SyncedResources.FallbackDirectory));
        }
        return result;
    }
}
