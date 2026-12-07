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
    private int Changes=>editBook==null?0:BookChanges(profiles.Presets,editBook);
    private static int BookChanges(PresetBook saved,PresetBook draftBook)
    {
        int changes=saved.Items.Keys.Union(draftBook.Items.Keys).Count(id=>!saved.Items.TryGetValue(id,out var before)||!draftBook.Items.TryGetValue(id,out var after)||before.Revision!=after.Revision);
        return changes+(saved.RefitPriority!=draftBook.RefitPriority?1:0)+(JsonSerializer.Serialize(saved.Miqote)!=JsonSerializer.Serialize(draftBook.Miqote)?1:0)+saved.Assignments.Keys.Union(draftBook.Assignments.Keys).Count(id=>saved.Assignments.GetValueOrDefault(id)!=draftBook.Assignments.GetValueOrDefault(id));
    }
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
            foreach(var preset in book.Items.Values)foreach(string integration in IntegrationIds.All)preset.Integration(integration);
            book.Selected=book.Assignments.GetValueOrDefault(selected)??book.Items.Keys.First();book.Migrated=true;Save();
        }
        if(editBook==null)DiscardPreset();
    }
    private void DiscardPreset()
    {
        Guid selection=editBook?.Selected??profiles.Presets.Selected;
        editBook=CopyBook(profiles.Presets);
        if(editBook.Items.ContainsKey(selection))editBook.Selected=selection;
        draft=Editing.Physics;
    }
    private void SelectPreset(Guid id)
    {
        if(!editBook!.Items.ContainsKey(id))id=editBook.Items.Keys.First();
        editBook.Selected=id;draft=Editing.Physics;
    }
    private ModSnapshot ReadMod(Guid collection,string directory)
    {
        var result=pi.GetIpcSubscriber<Guid,string,string,bool,bool,int,(int,(bool,int,Dictionary<string,List<string>>,bool,bool)?)>("Penumbra.GetCurrentModSettingsWithTemp").InvokeFunc(collection,directory,"",true,false,0);
        Check(result.Item1);
        return result.Item2 is {} value?new(value.Item1,value.Item2,BodyConfiguration.Copy(value.Item3),value.Item4):new(false,0,[],true);
    }
    private void SetMod(Guid collection,string directory,bool enabled)=>Check(pi.GetIpcSubscriber<Guid,string,string,bool,int>("Penumbra.TrySetMod.V5").InvokeFunc(collection,directory,"",enabled));
    private void SetOption(Guid collection,string directory,string group,IReadOnlyList<string> values)=>Check(pi.GetIpcSubscriber<Guid,string,string,string,IReadOnlyList<string>,int>("Penumbra.TrySetModSettings.V5").InvokeFunc(collection,directory,"",group,values));
    private void RestoreMod(Guid collection,string directory,ModSnapshot value)
    {
        if(value.Inherited){Check(pi.GetIpcSubscriber<Guid,string,string,bool,int>("Penumbra.TryInheritMod.V5").InvokeFunc(collection,directory,"",true));return;}
        foreach(var (group,options) in value.Options)SetOption(collection,directory,group,options);
        Check(pi.GetIpcSubscriber<Guid,string,string,int,int>("Penumbra.TrySetModPriority.V5").InvokeFunc(collection,directory,"",value.Priority));SetMod(collection,directory,value.Enabled);
    }
    private void ApplyPresets()
    {
        if(editBook==null||body==null||bodyCatalog==null||bank==null||Busy)return;
        var before=profiles.Presets;var after=CopyBook(editBook);
        var affected=PresetPlan.Affected(before,after,collections.Keys);
        foreach(var preset in after.Items.Values)
        {
            OverlayList.Validate(preset);
            appearance?.Validate(preset.Overlays);
            if(!bank.Valid(preset.Physics))throw new InvalidDataException("Invalid physics choices in "+preset.Name);
            preset.Body=bodyCatalog.Migrate(preset.Body).Choices;
            if(affected.Any(id=>after.Assignments.GetValueOrDefault(id)==preset.Id))
                foreach(string integration in IntegrationIds.All)ValidateIntegration(integration,preset.Integration(integration));
        }
        bool bodyChanged=PresetPlan.BodyChanged(before,after);
        string root=pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc(),folder=Path.Combine(root,body);
        string path=Path.Combine(folder,ManagedBody.FileName);byte[]? oldRecord=File.Exists(path)?File.ReadAllBytes(path):null;
        var oldBody=profiles.Body;var oldPhysics=profiles.Applied;var oldDisabled=profiles.RefitDisabled.ToHashSet();var oldBackups=new Dictionary<string,ModSnapshot>(profiles.IntegrationBackups);
        var snapshots=new Dictionary<(Guid,string),ModSnapshot>();
        foreach(Guid id in affected)
        {
            snapshots[(id,body)]=ReadMod(id,body);
            foreach(var mod in integrationMods)snapshots.TryAdd((id,mod.Directory),ReadMod(id,mod.Directory));
        }
        var nextBody=oldBody.ToDictionary(p=>p.Key,p=>BodyConfiguration.Copy(p.Value));var nextPhysics=oldPhysics.ToDictionary(p=>p.Key,p=>p.Value.ToArray());
        foreach(Guid id in affected)
        {
            if(after.Assignments.GetValueOrDefault(id) is {} assigned){nextBody[id]=BodyConfiguration.Copy(after.Items[assigned].Body);nextPhysics[id]=[..after.Items[assigned].Physics];}
            else{nextBody.Remove(id);nextPhysics.Remove(id);}
        }
        void ApplyChanges()
        {
            foreach(Guid id in affected)
            {
                if(after.Assignments.GetValueOrDefault(id) is {} assigned)
                {
                    var preset=after.Items[assigned];var previousId=before.Assignments.GetValueOrDefault(id);
                    if(previousId!=assigned)SetMod(id,body,true);
                    if(preset.Refits)profiles.RefitDisabled.Remove(id);else profiles.RefitDisabled.Add(id);
                    if(previousId!=assigned || !before.Items.TryGetValue(assigned,out var original) || JsonSerializer.Serialize(original.Integrations)!=JsonSerializer.Serialize(preset.Integrations))ApplyIntegrations(id,preset);
                }
                else{SetMod(id,body,false);profiles.RefitDisabled.Add(id);ReleaseIntegrations(id);Remove(id);}
            }
            profiles.Body=nextBody;profiles.Applied=nextPhysics;profiles.Presets=after;profiles.RefitPriority=after.RefitPriority;
            RecordBodyChoices(root);
            foreach(Guid id in affected)if(nextPhysics.ContainsKey(id))Sync(id);
            Save();
        }
        void Rollback()
        {
            foreach(var ((id,mod),snapshot) in snapshots)
            {
                if(mod==body)
                {
                    if(snapshot.Inherited)Check(pi.GetIpcSubscriber<Guid,string,string,bool,int>("Penumbra.TryInheritMod.V5").InvokeFunc(id,mod,"",true));
                    else {Check(pi.GetIpcSubscriber<Guid,string,string,int,int>("Penumbra.TrySetModPriority.V5").InvokeFunc(id,mod,"",snapshot.Priority));SetMod(id,mod,snapshot.Enabled);}
                }
                else RestoreMod(id,mod,snapshot);
            }
            profiles.Body=oldBody;profiles.Applied=oldPhysics;profiles.RefitDisabled=oldDisabled;profiles.IntegrationBackups=oldBackups;profiles.Presets=before;profiles.RefitPriority=before.RefitPriority;
            foreach(Guid id in affected){Remove(id);if(oldPhysics.ContainsKey(id))Sync(id);}Save();
        }
        try{ApplyChanges();}
        catch
        {
            if(oldRecord==null)File.Delete(path);else File.WriteAllBytes(path,oldRecord);
            Rollback();throw;
        }
        DiscardPreset();if(bodyChanged)fits.Reset();nextPoll=0;RedrawCollections(affected);status="Applied presets to "+affected.Length+" collection(s).";
    }
}
