using Dalamud.Plugin;
using System.Runtime.ExceptionServices;

namespace Aetherform;

internal static class PenumbraReload
{
    internal static void Run(IDalamudPluginInterface pi,string directory)
    {
        // Penumbra 1.7.2.1 validates the old SettingList before resizing it to the
        // reloaded group count. A shorter group list can therefore dereference a
        // missing group. Detach explicit settings, reload, and rebuild by name.
        var collections=pi.GetIpcSubscriber<Dictionary<Guid,string>>("Penumbra.GetCollections.V5").InvokeFunc();
        var read=pi.GetIpcSubscriber<Guid,string,string,bool,bool,int,(int,(bool,int,Dictionary<string,List<string>>,bool,bool)?)>("Penumbra.GetCurrentModSettingsWithTemp");
        var inherit=pi.GetIpcSubscriber<Guid,string,string,bool,int>("Penumbra.TryInheritMod.V5");
        var restore=new List<(Guid Id,ModSnapshot Settings)>();Exception? failure=null;
        static void Check(int result){if(result is not (0 or 1))throw new InvalidOperationException($"Penumbra reload returned error {result}.");}
        try
        {
            foreach(Guid id in collections.Keys.Where(id=>id!=Guid.Empty))
            {
                var result=read.InvokeFunc(id,directory,"",true,true,0);Check(result.Item1);
                if(result.Item2 is not {Item4:false} settings)continue;
                restore.Add((id,new(settings.Item1,settings.Item2,BodyConfiguration.Copy(settings.Item3),false)));
                Check(inherit.InvokeFunc(id,directory,"",true));
            }
            Check(pi.GetIpcSubscriber<string,string,int>("Penumbra.ReloadMod.V5").InvokeFunc(directory,""));
        }
        catch(Exception ex){failure=ex;}
        finally
        {
            foreach(var (id,settings) in restore)
                try
                {
                    Check(inherit.InvokeFunc(id,directory,"",false));
                    var available=pi.GetIpcSubscriber<string,string,IReadOnlyDictionary<string,(string[],int)>?>("Penumbra.GetAvailableModSettings.V5").InvokeFunc(directory,"")
                        ??throw new IOException("Could not read reloaded mod options.");
                    foreach(var (group,options) in settings.Options)
                    {
                        if(!available.TryGetValue(group,out var current))continue;
                        var valid=options.Where(current.Item1.Contains).ToArray();
                        if(options.Count>0&&valid.Length==0)continue; // Removed choices use the new authored default.
                        Check(pi.GetIpcSubscriber<Guid,string,string,string,IReadOnlyList<string>,int>("Penumbra.TrySetModSettings.V5").InvokeFunc(id,directory,"",group,valid));
                    }
                    Check(pi.GetIpcSubscriber<Guid,string,string,int,int>("Penumbra.TrySetModPriority.V5").InvokeFunc(id,directory,"",settings.Priority));
                    Check(pi.GetIpcSubscriber<Guid,string,string,bool,int>("Penumbra.TrySetMod.V5").InvokeFunc(id,directory,"",settings.Enabled));
                }
                catch(Exception ex){failure=failure==null?ex:new AggregateException("Reload or settings restoration failed.",failure,ex);}
        }
        if(failure!=null)ExceptionDispatchInfo.Capture(failure).Throw();
    }
}
