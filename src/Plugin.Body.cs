using System.Text.Json.Nodes;

namespace Aetherform;

public sealed partial class Plugin
{
    private BodyConfiguration? bodyCatalog;
    private string bodyCatalogPath = "", bindingFolder = "";
    private DateTime bodyCatalogStamp;
    private string bodyDataRevision="";
    private readonly Dictionary<int,int> bodyImcVariants=[];
    private string[] bodyMigrationNotes = [];
    private string repairTarget="";
    private int repairAttempts;
    private long retryBodyAt;
    private bool missingCatalogue;
    private void RepairBodyIfNeeded()
    {
        if(body==null||bodyReleaseCheck!=null||Busy||!bodyNeedsUpdate)return;
        string key=Path.Combine(ModRoot(),body)+"|"+installedBodyVersion+"|"+bodyRelease.Version;
        if(repairTarget!=key){repairTarget=key;repairAttempts=0;retryBodyAt=0;}
        if(repairAttempts>=3||Environment.TickCount64<retryBodyAt)return;
        repairAttempts++;
        retryBodyAt=Environment.TickCount64+10000L*repairAttempts;
        Install(true);
    }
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

    private sealed record BodyDescriptor(DateTime Stamp,JsonObject Metadata,string Catalogue,bool Managed);
    private readonly Dictionary<string,BodyDescriptor> descriptors=new(StringComparer.OrdinalIgnoreCase);
    private BodyDescriptor Describe(string folder)
    {
        string path=Path.Combine(folder,"meta.json");
        var stamp=File.GetLastWriteTimeUtc(path);
        if(descriptors.TryGetValue(folder,out var prior)&&prior.Stamp==stamp)return prior;
        metadataReads++;
        var meta=JsonNode.Parse(File.ReadAllBytes(path))!.AsObject();
        bool managed=ManagedBody.IsManaged(meta);
        return descriptors[folder]=new(stamp,meta,managed?Path.Combine(folder,ManagedBody.FileName):path,managed);
    }
    private (string Path,DateTime Stamp,JsonObject Data)? cachedCatalogue;
    private System.Text.Json.Nodes.JsonObject CachedCatalogue(string folder)
    {
        var descriptor=Describe(folder);
        var path=descriptor.Catalogue;
        var stamp=File.GetLastWriteTimeUtc(path);
        if(cachedCatalogue is {} prior && prior.Path==path && prior.Stamp==stamp)return prior.Data;
        var data=descriptor.Managed?JsonNode.Parse(File.ReadAllBytes(path))!["Catalogue"]!.AsObject():ManagedBody.Clean(descriptor.Metadata);
        cachedCatalogue=(path,stamp,data);
        return data;
    }
    private void LoadBodyChoices(string root)
    {
        if (body == null) { bodyCatalog=null;bodyCatalogPath="";return; }
        string folder=Path.Combine(root,body);string path=Describe(folder).Catalogue;var stamp=File.GetLastWriteTimeUtc(path);
        bool changed=path!=bodyCatalogPath || stamp!=bodyCatalogStamp;
        if(changed)
        {
            var metadata=CachedCatalogue(folder);
            bodyCatalog=new(metadata);bodyDataRevision=Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(metadata.ToJsonString())));
            bodyCatalogPath=path;bodyCatalogStamp=stamp;bindingFolder=folder;bindingSources.Clear();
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
        if(Describe(folder).Managed)return;
        var mapped=desired.ContainsKey(BodySelection.Smallclothes)
            ?BodySelection.ToMod(new BodyConfiguration(Describe(folder).Metadata),desired)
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
        var descriptor=Describe(folder);if(descriptor.Managed)return;
        var meta=descriptor.Metadata;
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
        Save();descriptors.Clear();bodyCatalogStamp=default;foreach(Guid id in active.Keys.Union(bodyActive.Keys).ToArray())Remove(id);
    }
    private void RecordBodyChoices(string root)
    {
        if(body==null)return;string folder=Path.Combine(root,body);
        ManagedBody.Write(Path.Combine(folder,ManagedBody.FileName),ManagedBody.Record(CachedCatalogue(folder),profiles.Presets));
    }
    private void FinishBodyUpdate(string root,BodyModUpdate update)
    {
        var originalSettings=bodyUpdateSettings;
        var originalProfiles=profiles.Body.ToDictionary(p=>p.Key,p=>BodyConfiguration.Copy(p.Value));
        var originalPhysics=profiles.Applied.ToDictionary(p=>p.Key,p=>p.Value.ToArray());
        var originalBook=CopyBook(profiles.Presets);
        update.Complete(()=>{ConvertBodyLayout(root,false);ReloadBody();RestoreBodySettings(root);RecordBodyChoices(root);foreach(var id in profiles.Applied.Keys.Where(collections.ContainsKey))Sync(id);},()=>
        {
            descriptors.Clear();cachedCatalogue=null;bodyCatalogPath="";
            profiles.Body=originalProfiles;profiles.Applied=originalPhysics;profiles.Presets=originalBook;bodyUpdateSettings=null;
            Recover(Save);
            Recover(ReloadBody);
            if(originalSettings!=null) foreach(var (id,saved) in originalSettings)
            {
                if(!collections.ContainsKey(id))continue;
                Recover(()=>SetBodyChoices(id,saved.Options));
                Recover(()=>Check(pi.GetIpcSubscriber<Guid,string,string,int,int>("Penumbra.TrySetModPriority.V5").InvokeFunc(id,body!,"",saved.Priority)));
                Recover(()=>SetMod(id,body!,saved.Enabled));
            }
            foreach(var id in active.Keys.Union(bodyActive.Keys).ToArray())Recover(()=>Remove(id));
        });
    }
    private void RedrawCollection(Guid collection) => RedrawCollections([collection]);
    private readonly HashSet<Guid> preparingBodies=[];
    private readonly RedrawQueue redrawQueue=new();
    private readonly SyncRevision syncRevision=new();

    // Read synchronously on the framework thread. Do not wait on workers or
    // include preview collections and background library generation.
    private long GetSyncRevision()
    {
        var read=pi.GetIpcSubscriber<int,(bool,bool,(Guid,string))>("Penumbra.GetCollectionForObject.V5");
        if(!read.HasFunction)return 0;
        var result=read.InvokeFunc(0);
        if(!result.Item1)return 0;
        var id=result.Item3.Item1;
        bool pending=redrawQueue.PendingForPlayer(id)||preparingBodies.Contains(id)
            ||appearanceJobs.ContainsKey(id)||waitingForAppearance.Contains(id)||fits.PreparingEquipped;
        var revision=syncRevision.Read(id,pending);
        if(AppearanceTrace.Enabled)AppearanceTrace.Record("actor",()=>new {index=0,found=true,
            collection=AppearanceTrace.Digest(id.ToString()),revision,pending});
        return revision;
    }
    private void RequestPlayerRedraw()=>redrawQueue.Player(Environment.TickCount64);
    private void RedrawCollections(IEnumerable<Guid> ids)=>redrawQueue.Collections(ids,Environment.TickCount64);
    private void FlushRedraws()
    {
        if(!redrawQueue.Due(Environment.TickCount64))return;
        var redraw=pi.GetIpcSubscriber<int,int,object>("Penumbra.RedrawObject.V5");
        if(!redraw.HasAction)return;
        var read=pi.GetIpcSubscriber<int,(bool,bool,(Guid,string))>("Penumbra.GetCollectionForObject.V5");
        redrawQueue.Flush(objects.Select(actor=>(int)actor.ObjectIndex),
            index=>{
                var result=read.InvokeFunc(index);
                if(index==0&&AppearanceTrace.Enabled)AppearanceTrace.Record("actor",()=>new {index,found=result.Item1,
                    collection=AppearanceTrace.Digest(result.Item3.Item1.ToString())});
                return result.Item1?result.Item3.Item1:null;
            },
            id=>{
                bool bodyPending=preparingBodies.Contains(id),building=appearanceJobs.ContainsKey(id),waiting=waitingForAppearance.Contains(id);
                if(AppearanceTrace.Enabled)AppearanceTrace.Record("readiness",()=>new {
                    collection=AppearanceTrace.Digest(id.ToString()),bodyPending,building,waiting,appearanceRevision,workers=background.Count});
                return !bodyPending&&!building&&!waiting&&(id!=wardrobeLivePresetSource||!fits.PreparingEquipped);
            },
            index=>{
                redraw.InvokeAction(index,0);
                redraws++;
                if(index==0)syncRevision.Redrawn();
                AppearanceTrace.Record("redraw-request",()=>new {index,appearanceRevision});
            });
    }
}
