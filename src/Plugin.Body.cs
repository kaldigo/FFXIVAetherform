using System.Text.Json.Nodes;

namespace Aetherform;

public sealed partial class Plugin
{
    private BodyConfiguration? bodyCatalog;
    private Dictionary<string,List<string>>? bodyDraft;
    private string bodyCatalogPath = "";
    private DateTime bodyCatalogStamp;
    private Guid bodyDraftCollection;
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

    private Dictionary<string,List<string>> CurrentBodyChoices(Guid collection)
    {
        if (body == null) return [];
        var result=pi.GetIpcSubscriber<Guid,string,string,bool,bool,int,
            (int,(bool,int,Dictionary<string,List<string>>,bool,bool)?)>("Penumbra.GetCurrentModSettingsWithTemp")
            .InvokeFunc(collection,body,"",true,false,0);
        if(result.Item1!=0)throw new IOException("Could not read the collection's body settings from Penumbra.");
        if (result.Item2 is not {} saved) return [];
        return BodyConfiguration.Copy(saved.Item3);
    }
    private void LoadBodyChoices(string root,bool fromPenumbra=false)
    {
        if (body == null) { bodyCatalog=null;bodyDraft=null;return; }
        string path=Path.Combine(root,body,"meta.json");var stamp=File.GetLastWriteTimeUtc(path);
        bool changed=path!=bodyCatalogPath || stamp!=bodyCatalogStamp;
        if(changed)
        {
            bodyCatalog=new(JsonNode.Parse(File.ReadAllBytes(path))!.AsObject());
            bodyCatalogPath=path;bodyCatalogStamp=stamp;
        }
        if(selected==Guid.Empty || !collections.ContainsKey(selected)) return;
        if (!fromPenumbra && !changed && bodyDraft!=null && bodyDraftCollection==selected) return;
        var prior=!fromPenumbra && bodyDraftCollection==selected && bodyDraft!=null ? bodyDraft :
            !fromPenumbra && profiles.Body.TryGetValue(selected,out var saved) ? saved : CurrentBodyChoices(selected);
        var migrated=bodyCatalog!.Migrate(prior);
        bodyDraft=migrated.Choices;
        if(migrated.Changes.Length>0 || bodyDraftCollection!=selected)bodyMigrationNotes=migrated.Changes;
        bodyDraftCollection=selected;
        if(fromPenumbra || !profiles.Body.ContainsKey(selected))
        {profiles.Body[selected]=BodyConfiguration.Copy(bodyDraft);Save();}
    }
    private void SetBodyChoices(Guid collection,IReadOnlyDictionary<string,List<string>> desired)
    {
        foreach(var (group,values) in desired)
            Check(pi.GetIpcSubscriber<Guid,string,string,string,IReadOnlyList<string>,int>("Penumbra.TrySetModSettings.V5")
                .InvokeFunc(collection,body!,"",group,values));
    }
    private void ReloadBody() => Check(pi.GetIpcSubscriber<string,string,int>("Penumbra.ReloadMod.V5").InvokeFunc(body!,""));
    private void RecordBodyChoices(string root)
    {
        if(body==null)return;
        string path=Path.Combine(root,body,"meta.json");var meta=JsonNode.Parse(File.ReadAllBytes(path))!.AsObject();var catalog=new BodyConfiguration(meta);
        var summary=catalog.Summarize(meta,profiles.Body,collections);
        BodyConfiguration.Commit(path,summary,ReloadBody,ReloadBody);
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
    private void ApplyBodyChoices()
    {
        if(body==null || bodyCatalog==null || bodyDraft==null || bodyDraftCollection!=selected) return;
        string root=pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc();
        string path=Path.Combine(root,body,"meta.json");var metadata=JsonNode.Parse(File.ReadAllBytes(path))!.AsObject();
        var previous=CurrentBodyChoices(selected);var desired=bodyCatalog.Migrate(bodyDraft);
        var profilesAfter=profiles.Body.ToDictionary(p=>p.Key,p=>BodyConfiguration.Copy(p.Value));profilesAfter[selected]=BodyConfiguration.Copy(desired.Choices);
        var summary=bodyCatalog.Summarize(metadata,profilesAfter,collections);
        var beforeProfiles=profiles.Body;
        BodyConfiguration.Commit(path,summary,
            ()=>{ReloadBody();SetBodyChoices(selected,desired.Choices);profiles.Body=profilesAfter;Save();},
            ()=>{ReloadBody();SetBodyChoices(selected,previous);profiles.Body=beforeProfiles;Save();});
        bodyDraft=desired.Choices;bodyMigrationNotes=desired.Changes;
        versions.Clear();bodyCatalogStamp=default;fits.Reset();nextPoll=0;
        RedrawCollection(selected);status="Body settings applied to "+collections[selected]+".";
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
