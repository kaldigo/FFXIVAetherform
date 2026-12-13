using System.Text.Json.Nodes;

namespace Aetherform;

public sealed partial class Plugin
{
    private BodyConfiguration? bodyCatalog;
    private string bodyCatalogPath = "";
    private DateTime bodyCatalogStamp;
    private string bodyDataRevision="";
    private readonly Dictionary<int,int> bodyImcVariants=[];
    private string[] bodyMigrationNotes = [];
    private readonly HashSet<string> automaticBodyAttempts = [];
    private bool automaticBodyUpdate;
    private BodySetup.Release bodyRelease=BodySetup.Package;
    private Task<BodySetup.Release>? bodyReleaseCheck;

    private void PollBodyRelease()
    {
        if(bodyReleaseCheck is not {IsCompleted:true} task)return;
        bodyReleaseCheck=null;
        try{bodyRelease=task.GetAwaiter().GetResult();}
        catch(Exception ex){log.Warning(ex,"Could not check the latest body release; retaining the bundled verified release.");}
    }

    private (string Path,DateTime Stamp,System.Text.Json.Nodes.JsonObject Data)? cachedCatalogue;
    private System.Text.Json.Nodes.JsonObject CachedCatalogue(string folder)
    {
        var path=ManagedBody.CataloguePath(folder);
        var stamp=File.GetLastWriteTimeUtc(path);
        if(cachedCatalogue is {} prior && prior.Path==path && prior.Stamp==stamp)return prior.Data;
        var data=ManagedBody.ReadCatalogue(folder);
        cachedCatalogue=(path,stamp,data);
        return data;
    }
    private void LoadBodyChoices(string root)
    {
        if (body == null) { bodyCatalog=null;return; }
        string folder=Path.Combine(root,body);string path=ManagedBody.CataloguePath(folder);var stamp=File.GetLastWriteTimeUtc(path);
        bool changed=path!=bodyCatalogPath || stamp!=bodyCatalogStamp;
        if(changed)
        {
            var metadata=CachedCatalogue(folder);
            bodyCatalog=new(metadata);bodyDataRevision=Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(metadata.ToJsonString())));
            bodyCatalogPath=path;bodyCatalogStamp=stamp;
        }
        InitializePresets();
        if(profiles.Presets.Migrated && !Busy)ConvertBodyLayout(root,true);
        if (editBook!=null && bodyCatalog!=null)
        {
            if(changed)
            {
                foreach(var preset in profiles.Presets.Items.Values.Concat(editBook.Items.Values))
                {preset.Body=bodyCatalog.Migrate(preset.Body).Choices;BodySelection.Unify(bodyCatalog,preset.Body);}
                foreach(var (id,preset) in profiles.Presets.Assignments)
                    if(preset.HasValue&&collections.ContainsKey(id))profiles.Body[id]=BodyConfiguration.Copy(profiles.Presets.Items[preset.Value].Body);
                Save();
            }
        }
    }

    private void SetBodyChoices(Guid collection,IReadOnlyDictionary<string,List<string>> desired)
    {
        string folder=Path.Combine(pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc(),body!);
        if(ManagedBody.IsManaged(JsonNode.Parse(File.ReadAllBytes(Path.Combine(folder,"meta.json")))!.AsObject()))return;
        var mapped=desired.ContainsKey(BodySelection.Smallclothes)
            ?BodySelection.ToMod(new BodyConfiguration(JsonNode.Parse(File.ReadAllBytes(Path.Combine(pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc(),body!,"meta.json")))!.AsObject()),desired)
            :desired;
        foreach(var (group,values) in mapped)
            Check(pi.GetIpcSubscriber<Guid,string,string,string,IReadOnlyList<string>,int>("Penumbra.TrySetModSettings.V5")
                .InvokeFunc(collection,body!,"",group,values));
    }
    private void ReloadBody() => PenumbraReload.Run(pi,body!);
    private int BodyVariantCount(int primary)
    {
        if(bodyImcVariants.TryGetValue(primary,out int count))return count;
        byte[]? bytes=gameData.GetFile($"chara/equipment/e{primary:D4}/e{primary:D4}.imc")?.Data;
        if(bytes==null||bytes.Length<4)return bodyImcVariants[primary]=0;
        return bodyImcVariants[primary]=BitConverter.ToUInt16(bytes,0);
    }
    private void ConvertBodyLayout(string root,bool reload)
    {
        if(body==null)return;string folder=Path.Combine(root,body),path=Path.Combine(folder,"meta.json"),record=Path.Combine(folder,ManagedBody.FileName);
        var meta=JsonNode.Parse(File.ReadAllBytes(path))!.AsObject();if(ManagedBody.IsManaged(meta))return;
        var catalogue=ManagedBody.Clean(meta);var controls=new BodyConfiguration(catalogue);
        foreach(var preset in profiles.Presets.Items.Values){preset.Body=controls.Migrate(preset.Body).Choices;BodySelection.Unify(controls,preset.Body);}
        byte[]? old=File.Exists(record)?File.ReadAllBytes(record):null;
        try
        {
            ManagedBody.Write(record,ManagedBody.Record(catalogue,profiles.Presets));var flattened=ManagedBody.Flatten(catalogue,BodyVariantCount);
            if(reload)BodyConfiguration.Commit(path,flattened,ReloadBody,ReloadBody);else ManagedBody.Write(path,flattened);
        }
        catch{if(old==null)Aether.IO.AtomicFile.Delete(record);else Aether.IO.AtomicFile.WriteAllBytes(record,old);throw;}
        foreach(var (id,preset) in profiles.Presets.Assignments)
            if(preset.HasValue&&collections.ContainsKey(id))
            {profiles.Body[id]=BodyConfiguration.Copy(profiles.Presets.Items[preset.Value].Body);profiles.Applied[id]=[..profiles.Presets.Items[preset.Value].Physics];}
        Save();versions.Clear();bodyCatalogStamp=default;foreach(Guid id in active.Keys.Union(bodyActive.Keys).ToArray())Remove(id);
    }
    private void RecordBodyChoices(string root)
    {
        if(body==null)return;string folder=Path.Combine(root,body);
        ManagedBody.Write(Path.Combine(folder,ManagedBody.FileName),ManagedBody.Record(ManagedBody.ReadCatalogue(folder),profiles.Presets));
    }
    private void FinishBodyUpdate(string root,BodyModUpdate update)
    {
        var originalSettings=bodyUpdateSettings;
        var originalProfiles=profiles.Body.ToDictionary(p=>p.Key,p=>BodyConfiguration.Copy(p.Value));
        var originalPhysics=profiles.Applied.ToDictionary(p=>p.Key,p=>p.Value.ToArray());
        var originalBook=CopyBook(profiles.Presets);
        update.Complete(()=>{ConvertBodyLayout(root,false);ReloadBody();RestoreBodySettings(root);RecordBodyChoices(root);foreach(var id in profiles.Applied.Keys.Where(collections.ContainsKey))Sync(id);},()=>
        {
            ReloadBody();
            if(originalSettings!=null) foreach(var (id,saved) in originalSettings)
            {
                if(!collections.ContainsKey(id))continue;
                SetBodyChoices(id,saved.Options);
                Check(pi.GetIpcSubscriber<Guid,string,string,int,int>("Penumbra.TrySetModPriority.V5").InvokeFunc(id,body!,"",saved.Priority));
                Check(pi.GetIpcSubscriber<Guid,string,string,bool,int>("Penumbra.TrySetMod.V5").InvokeFunc(id,body!,"",saved.Enabled));
            }
            foreach(var id in active.Keys.Union(bodyActive.Keys).ToArray())Remove(id);profiles.Body=originalProfiles;profiles.Applied=originalPhysics;profiles.Presets=originalBook;bodyUpdateSettings=null;Save();
        });
    }
    private void RedrawCollection(Guid collection) => RedrawCollections([collection]);
    private readonly HashSet<Guid> pendingCollections=[];
    private readonly HashSet<Guid> preparingBodies=[];
    private bool pendingPlayer;
    private long redrawAfter,redrawLimit;
    private void RequestPlayerRedraw(){pendingPlayer=true;ScheduleRedraw();}
    private void RedrawCollections(IEnumerable<Guid> ids)
    {
        int before=pendingCollections.Count;
        pendingCollections.UnionWith(ids);
        if(pendingCollections.Count>before)ScheduleRedraw();
    }
    private void ScheduleRedraw()
    {
        long now=Environment.TickCount64;
        if(redrawLimit==0)redrawLimit=now+4500;
        redrawAfter=now+250;
    }
    private void FlushRedraws()
    {
        var now=Environment.TickCount64;
        if(redrawLimit==0 || now<redrawLimit && (now<redrawAfter || appearanceJob!=null || preparingBodies.Overlaps(pendingCollections)))return;
        var affected=pendingCollections.ToHashSet();
        bool player=pendingPlayer;
        pendingPlayer=false;pendingCollections.Clear();redrawLimit=0;
        if(!pi.GetIpcSubscriber<int,int,object>("Penumbra.RedrawObject.V5").HasAction)return;
        if(player)pi.GetIpcSubscriber<int,int,object>("Penumbra.RedrawObject.V5").InvokeAction(0,0);
        if(affected.Count==0)return;
        var read=pi.GetIpcSubscriber<int,(bool,bool,(Guid,string))>("Penumbra.GetCollectionForObject.V5");
        var redraw=pi.GetIpcSubscriber<int,int,object>("Penumbra.RedrawObject.V5");
        foreach(var actor in objects)
        {
            int index=actor.ObjectIndex;
            if(player&&index==0)continue;
            var assigned=read.InvokeFunc(index);
            if(assigned.Item1 && affected.Contains(assigned.Item3.Item1)) redraw.InvokeAction(index,0);
        }
    }
}
