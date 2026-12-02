using System.Text.Json.Nodes;

namespace Aetherform;

public sealed partial class Plugin
{
    private BodyConfiguration? bodyCatalog;
    private string bodyCatalogPath = "";
    private DateTime bodyCatalogStamp;
    private bool bodyHasNailColors;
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

    private void LoadBodyChoices(string root)
    {
        if (body == null) { bodyCatalog=null;return; }
        string path=Path.Combine(root,body,"meta.json");var stamp=File.GetLastWriteTimeUtc(path);
        bool changed=path!=bodyCatalogPath || stamp!=bodyCatalogStamp;
        if(changed)
        {
            var metadata=JsonNode.Parse(File.ReadAllBytes(path))!.AsObject();
            bodyCatalog=new(metadata);bodyHasNailColors=metadata["Groups"]!.AsArray().Any(g=>g!["Name"]?.GetValue<string>()==NailMaterials.GroupName);
            bodyCatalogPath=path;bodyCatalogStamp=stamp;
        }
        InitializePresets();
        if(profiles.Presets.Migrated && !Busy && !bodyHasNailColors)RecordBodyChoices(root);
        if (editBook!=null && bodyCatalog!=null)
        {
            if(changed)
            {
                foreach(var preset in profiles.Presets.Items.Values.Concat(editBook.Items.Values))
                {preset.Body=bodyCatalog.Migrate(preset.Body).Choices;BodySelection.Unify(bodyCatalog,preset.Body);}
                Save();
            }
        }
    }

    private void SetBodyChoices(Guid collection,IReadOnlyDictionary<string,List<string>> desired)
    {
        var mapped=desired.ContainsKey(BodySelection.Smallclothes)
            ?BodySelection.ToMod(new BodyConfiguration(JsonNode.Parse(File.ReadAllBytes(Path.Combine(pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc(),body!,"meta.json")))!.AsObject()),desired)
            :desired;
        foreach(var (group,values) in mapped)
            Check(pi.GetIpcSubscriber<Guid,string,string,string,IReadOnlyList<string>,int>("Penumbra.TrySetModSettings.V5")
                .InvokeFunc(collection,body!,"",group,values));
    }
    private void ReloadBody() => Check(pi.GetIpcSubscriber<string,string,int>("Penumbra.ReloadMod.V5").InvokeFunc(body!,""));
    private void RecordBodyChoices(string root)
    {
        if(body==null)return;
        string path=Path.Combine(root,body,"meta.json");var meta=JsonNode.Parse(File.ReadAllBytes(path))!.AsObject();var catalog=new BodyConfiguration(meta);
        var summary=catalog.Summarize(meta,profiles.Body,collections);
        if(profiles.Presets.Migrated)NailMaterials.AddOptions(Path.GetDirectoryName(path)!,summary,profiles.Presets.Items.Values);
        BodyConfiguration.Commit(path,summary,()=>{ReloadBody();if(profiles.Presets.Migrated)foreach(var (collection,preset) in profiles.Presets.Assignments)if(preset.HasValue&&collections.ContainsKey(collection))SetOption(collection,body,NailMaterials.GroupName,[preset.Value.ToString("N")]);},ReloadBody);
        versions.Clear();bodyCatalogStamp=default;
    }
    private void FinishBodyUpdate(string root,BodyModUpdate update)
    {
        var originalSettings=bodyUpdateSettings;
        var originalProfiles=profiles.Body.ToDictionary(p=>p.Key,p=>BodyConfiguration.Copy(p.Value));
        update.Complete(()=>{ReloadBody();RestoreBodySettings(root);RecordBodyChoices(root);},()=>
        {
            ReloadBody();
            if(originalSettings!=null) foreach(var (id,saved) in originalSettings)
            {
                if(!collections.ContainsKey(id))continue;
                SetBodyChoices(id,saved.Options);
                Check(pi.GetIpcSubscriber<Guid,string,string,int,int>("Penumbra.TrySetModPriority.V5").InvokeFunc(id,body!,"",saved.Priority));
                Check(pi.GetIpcSubscriber<Guid,string,string,bool,int>("Penumbra.TrySetMod.V5").InvokeFunc(id,body!,"",saved.Enabled));
            }
            profiles.Body=originalProfiles;bodyUpdateSettings=null;Save();
        });
    }
    private void RedrawCollection(Guid collection) => RedrawCollections([collection]);
    private void RedrawCollections(IEnumerable<Guid> collectionsToRedraw)
    {
        var affected=collectionsToRedraw.ToHashSet();
        var read=pi.GetIpcSubscriber<int,(bool,bool,(Guid,string))>("Penumbra.GetCollectionForObject.V5");
        var redraw=pi.GetIpcSubscriber<int,int,object>("Penumbra.RedrawObject.V5");
        foreach(var actor in objects)
        {
            int index=actor.ObjectIndex;
            var assigned=read.InvokeFunc(index);
            if(assigned.Item1 && affected.Contains(assigned.Item3.Item1)) redraw.InvokeAction(index,0);
        }
    }
}
