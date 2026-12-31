using System.Text.Json;
using System.Text.Json.Nodes;

namespace Aetherform;

internal sealed record ModSnapshot(bool Enabled,int Priority,Dictionary<string,List<string>> Options,bool Inherited);

public sealed partial class Plugin
{
    private PresetBook? editBook;
    private AetherPreset Editing=>editBook!.Items[editBook.Selected];
    private static PresetBook CopyBook(PresetBook book)=>JsonSerializer.Deserialize<PresetBook>(JsonSerializer.Serialize(book))!;
    private bool Busy=>download!=null||bodyUpdate!=null||installing!=null;
    private int Changes=>editBook==null?0:PresetPlan.Changes(profiles.Presets,editBook);
    private void InitializePresets()
    {
        if(bodyCatalog==null||bank==null)return;
        if(!profiles.Presets.Migrated)
        {
            var book=profiles.Presets;book.RefitPriority=profiles.RefitPriority;
            foreach(var (id,name) in collections.Where(p=>p.Key!=Guid.Empty))
            {
                var current=ReadMod(id,body!);
                var choices=bodyCatalog.Migrate(profiles.Body.GetValueOrDefault(id)??current.Options).Choices;
                BodySelection.Unify(bodyCatalog,choices);
                bool refits=!profiles.RefitDisabled.Contains(id);
                var physics=profiles.Applied.TryGetValue(id,out var picks)&&bank.Valid(picks)?picks:bank.Defaults;
                var same=book.Items.Values.FirstOrDefault(p=>JsonSerializer.Serialize(p.Body)==JsonSerializer.Serialize(choices)&&p.Physics.SequenceEqual(physics)&&p.Refits==refits);
                if(same==null){string label=book.Items.Count==0?"Default":name;while(book.Items.Values.Any(p=>p.Name==label))label+=" copy";same=book.Add(label);same.Body=choices;same.Physics=[..physics];same.Refits=refits;}
                book.Assignments[id]=current.Enabled?same.Id:null;
            }
            if(book.Items.Count==0){var first=book.Add("Default");first.Body=bodyCatalog.Migrate(new Dictionary<string,List<string>>()).Choices;first.Physics=bank.Defaults;}
            foreach(var (name,picks) in profiles.Named.Where(p=>bank.Valid(p.Value)))
            {
                string label=name;while(book.Items.Values.Any(p=>p.Name.Equals(label,StringComparison.OrdinalIgnoreCase)))label+=" copy";
                var named=book.Add(label,book.Items.Values.First());named.Physics=[..picks];
            }
            book.Selected=book.Assignments.GetValueOrDefault(selected)??book.Items.Keys.First();book.Migrated=true;Save();
        }
        if(!profiles.Presets.LibraryDefaultsMigrated&&AetherloomAvailable())
        {
            foreach(var preset in profiles.Presets.Items.Values.Where(p=>p.Refits))
            {
                preset.LibraryRefits=true;
                if(editBook?.Items.GetValueOrDefault(preset.Id) is {} editing)editing.LibraryRefits=true;
            }
            profiles.Presets.LibraryDefaultsMigrated=true;
            Save();
        }
        if(editBook==null)DiscardPreset();
    }
    private void DiscardPreset()
    {
        CancelStage();
        Guid selection=editBook?.Selected??profiles.Presets.Selected;
        editBook=CopyBook(profiles.Presets);
        if(editBook.Items.ContainsKey(selection))editBook.Selected=selection;
    }
    private void SelectPreset(Guid id)
    {
        if(!editBook!.Items.ContainsKey(id))id=editBook.Items.Keys.First();
        editBook.Selected=id;
    }
    private ModSnapshot ReadMod(Guid collection,string directory)
    {
        var value=ReadSettings(collection,directory,true);
        return value is {} v?new(v.Enabled,v.Priority,BodyConfiguration.Copy(v.Options),v.Inherited):new(false,0,[],true);
    }
    private void SetMod(Guid collection,string directory,bool enabled)=>Check(pi.GetIpcSubscriber<Guid,string,string,bool,int>("Penumbra.TrySetMod.V5").InvokeFunc(collection,directory,"",enabled));
    private void CancelStage()
    {
        if(stagedPreset!=null)preparingBodies.ExceptWith(stagedPreset.Assignments.Keys);
        stagedPreset=null;stageDeadline=0;waitingForSettings=false;beforeStage.Clear();switchAfterApply=null;
    }
    private Guid? switchAfterApply;
    private enum ApplyResult { Blocked, Preparing, Applied }
    private PresetBook? stagedPreset;
    private readonly Dictionary<Guid,PreparedBody> beforeStage=[];
    private long stageDeadline;
    private bool waitingForSettings;
    private ApplyResult WaitForSettings()
    {
        if(!waitingForSettings)stageDeadline=Environment.TickCount64+15000;
        waitingForSettings=true;
        stagedPreset=CopyBook(editBook!);
        status="Aetherform settings are in use. Retrying the pending changes…";
        nextPoll=Environment.TickCount64+500;
        return ApplyResult.Preparing;
    }
    private void ResumePreset()
    {
        if(stagedPreset is not {} staged)return;
        if(Environment.TickCount64>stageDeadline)
        {
            bool locked=waitingForSettings;
            CancelStage();
            if(locked){status="Aetherform settings are still in use. Your changes are pending. Close the other writer and apply again.";return;}
            throw new TimeoutException("Body preparation timed out. Check the shape download status and retry.");
        }
        if(editBook==null||PresetPlan.Changes(staged,editBook)!=0)
        {
            CancelStage();status="Settings changed during preparation. Apply when ready.";
            return;
        }
        var target=switchAfterApply;
        preparingBodies.ExceptWith(staged.Assignments.Keys);
        stagedPreset=null;
        try
        {
            var result=ApplyPresets();
            if(result==ApplyResult.Applied && target.HasValue)SelectPreset(target.Value);
            if(result==ApplyResult.Blocked)CancelStage();
        }
        catch{CancelStage();throw;}
    }
    private ApplyResult ApplyAndSwitch(Guid target)
    {
        var result=ApplyPresets();
        if(result==ApplyResult.Applied)SelectPreset(target);
        if(result==ApplyResult.Preparing)switchAfterApply=target;
        return result;
    }
    private ApplyResult ApplyPresets()
    {
        if(editBook==null||body==null||bodyCatalog==null||bank==null||Busy||stagedPreset!=null)return ApplyResult.Blocked;
        var before=profiles.Presets;var after=CopyBook(editBook);
        var affected=PresetPlan.Affected(before,after,collections.Keys);
        foreach(var preset in after.Items.Values)
        {
            preset.Customise?.Validate();
            if(preset.Customise!=null)
            {
                string layout=Layout();
                if(layout=="")preset.Customise.Matrices();
                else Aetherform.Geometry.ShapeRefit.Matrices(layout,preset.Customise);
            }
            OverlayList.Validate(preset);
            appearance?.Validate(preset.Overlays);
            if(!bank.Valid(preset.Physics))throw new InvalidDataException("Invalid physics choices in "+preset.Name);
            preset.Body=bodyCatalog.Migrate(preset.Body).Choices;
        }
        bool bodyChanged=PresetPlan.BodyChanged(before,after);
        string root=pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc(),folder=Path.Combine(root,body);
        string path=Path.Combine(folder,ManagedBody.FileName);
        // A cache miss reads the same settings file before we can publish it.
        JsonObject catalogue;
        try{catalogue=CachedCatalogue(folder);}
        catch(IOException ex)when(Aether.IO.AtomicFile.IsSharingViolation(ex)){return WaitForSettings();}
        var oldBody=profiles.Body;var oldPhysics=profiles.Applied;var oldDisabled=profiles.RefitDisabled.ToHashSet();
        var snapshots=new Dictionary<(Guid,string),ModSnapshot>();
        foreach(Guid id in affected)
        {
            if(preparedBodies.TryGetValue(id,out var prior)&&prior.Files.IsCompletedSuccessfully && bodyActive.TryGetValue(id,out var live)&&live.Key==prior.Key)
                beforeStage[id]=prior;
            var current=ReadMod(id,body);
            snapshots[(id,body)]=current;
            if(after.Assignments.GetValueOrDefault(id) is {} assigned)
                if(Book(id)==null||!preparedActive.Contains(id))
                    SyncBody(id,folder,after.Items[assigned],current.Priority,true);
        }
        if(affected.Any(id=>after.Assignments.GetValueOrDefault(id)!=null && preparingBodies.Contains(id)))
        {
            stagedPreset=CopyBook(editBook);
            if(stageDeadline==0||waitingForSettings)stageDeadline=Environment.TickCount64+3600000;
            waitingForSettings=false;
            status="Preparing body files…";nextPoll=Environment.TickCount64+250;
            return ApplyResult.Preparing;
        }
        var nextBody=oldBody.ToDictionary(p=>p.Key,p=>BodyConfiguration.Copy(p.Value));var nextPhysics=oldPhysics.ToDictionary(p=>p.Key,p=>p.Value.ToArray());
        foreach(Guid id in affected)
        {
            if(after.Assignments.GetValueOrDefault(id) is {} assigned){nextBody[id]=BodyConfiguration.Copy(after.Items[assigned].Body);nextPhysics[id]=[..after.Items[assigned].Physics];}
            else{nextBody.Remove(id);nextPhysics.Remove(id);}
        }
        // Commit the settings before changing any live collection. A busy
        // file can then use the normal staged apply, including cancel/switch.
        byte[] record=ManagedBody.Encode(ManagedBody.Record(catalogue,after));
        if(!Aether.IO.AtomicFile.TryExchange(path,record,out var oldRecord))return WaitForSettings();
        stageDeadline=0;
        waitingForSettings=false;
        void ApplyChanges()
        {
            foreach(Guid id in affected)
            {
                if(after.Assignments.GetValueOrDefault(id) is {} assigned)
                {
                    var preset=after.Items[assigned];var previousId=before.Assignments.GetValueOrDefault(id);
                    if(previousId!=assigned)SetMod(id,body,true);
                    if(preset.Refits)profiles.RefitDisabled.Remove(id);else profiles.RefitDisabled.Add(id);
                }
                else{SetMod(id,body,false);profiles.RefitDisabled.Add(id);Remove(id);}
            }
            profiles.Body=nextBody;profiles.Applied=nextPhysics;profiles.Presets=after;profiles.RefitPriority=after.RefitPriority;
            foreach(Guid id in affected)if(nextPhysics.ContainsKey(id))Sync(id);
            Save();
        }
        void Rollback()
        {
            profiles.Body=oldBody;profiles.Applied=oldPhysics;profiles.RefitDisabled=oldDisabled;profiles.Presets=before;profiles.RefitPriority=before.RefitPriority;
            Recover(Save);
            if(oldRecord==null||!record.AsSpan().SequenceEqual(oldRecord))
                Recover(()=>{if(oldRecord==null)Aether.IO.AtomicFile.Delete(path);else Aether.IO.AtomicFile.WriteAllBytes(path,oldRecord);});
            foreach(var ((id,mod),snapshot) in snapshots)
            {
                if(snapshot.Inherited)Recover(()=>Check(pi.GetIpcSubscriber<Guid,string,string,bool,int>("Penumbra.TryInheritMod.V5").InvokeFunc(id,mod,"",true)));
                else Recover(()=>SetMod(id,mod,snapshot.Enabled));
            }
            foreach(Guid id in affected)
            {
                Recover(()=>Remove(id));
                if(beforeStage.TryGetValue(id,out var prior))preparedBodies[id]=prior;
                if(oldPhysics.ContainsKey(id))Recover(()=>Sync(id));
            }
            CancelStage();
            RedrawCollections(affected);
        }
        try{ApplyChanges();}
        catch{Rollback();throw;}
        foreach(var id in affected)RefreshStandalone(id);
        DiscardPreset();if(bodyChanged)fits.Reset();nextPoll=0;
        // Overlay changes request their own redraw only after the final materials exist.
        var changed=affected.Where(id=>before.Assignments.GetValueOrDefault(id)!=after.Assignments.GetValueOrDefault(id) ||
            after.Assignments.GetValueOrDefault(id) is {} assigned && (!before.Items.TryGetValue(assigned,out var old) ||
            !PresetPlan.SameBody(old,after.Items[assigned]) || !old.Physics.SequenceEqual(after.Items[assigned].Physics)));
        RedrawCollections(changed);
        status="Applied presets to "+affected.Length+" collection(s).";
        return ApplyResult.Applied;
    }
}
