using System.Text.Json;
using AetherglassUI;
using Dalamud.Bindings.ImGui;
using Aetherform.Geometry;

namespace Aetherform;

public sealed partial class Plugin
{
    private readonly SettingsPage integrationPage=new();
    private CustomiseMorphStore.Choice[] customiseChoices=[];
    private bool customiseLoaded;
    private string customiseStatus="";
    private string customiseCatalogueRevision="";
    private AetherPreset? wardrobeLivePreset;
    private Guid wardrobeLivePresetSource;
    private string MorphCache=>Path.Combine(pi.GetPluginConfigDirectory(),"geometry-morphs");
    private void RefreshCustomise()
    {
        try{customiseChoices=CustomiseMorphStore.Read(CustomiseMorphStore.DirectoryPath);customiseCatalogueRevision=JsonSerializer.Serialize(customiseChoices.Select(c=>new{c.Id,Revision=c.Morph.Revision}));customiseStatus="";}
        catch(Exception ex){customiseStatus=ex.GetBaseException().Message;}
        customiseLoaded=true;
    }
    private BodyGeometryMorph? CollectionMorph(Guid collection)=>wardrobeLivePreset!=null&&collection==wardrobeLivePresetSource?wardrobeLivePreset.Customise:preparedFits.TryGetValue(collection,out var restored)?restored.Customise:profiles.Presets.Assignments.GetValueOrDefault(collection) is {} id&&profiles.Presets.Items.TryGetValue(id,out var preset)?preset.Customise:null;
    private Dictionary<string,List<string>>? CollectionBody(Guid collection)=>wardrobeLivePreset!=null&&collection==wardrobeLivePresetSource?BodyConfiguration.Copy(wardrobeLivePreset.Body):preparedFits.TryGetValue(collection,out var restored)?BodyConfiguration.Copy(restored.Body):profiles.Body.TryGetValue(collection,out var choices)?BodyConfiguration.Copy(choices):null;
    private string GeometryMorphCatalogue()
    {
        RefreshCustomise();return JsonSerializer.Serialize(new{Version=1,Status=customiseStatus,Presets=customiseChoices.Select(c=>new{c.Id,c.Name,Revision=c.Morph.Revision,Bones=c.Morph.Bones.Count})});
    }
    private Dictionary<string,string> MorphBody(AetherPreset preset,IReadOnlyDictionary<string,string> files,string layout="")=>preset.Customise==null?new(files):CustomiseMorphStore.ApplyForLayout(MorphCache,files,preset.Customise,path=>gameData.GetFile(path)?.Data??throw new FileNotFoundException(path),layout);
    private void DrawIntegrations()
    {
        if(!Ready())return;if(!customiseLoaded)RefreshCustomise();
        integrationPage.Draw("integrations",[new AetherglassUI.Group("customise","Customise+",new Topic("Body shape",new Setting("customise-preset","Preset",DrawCustomiseControls){Layout=FieldLayout.FullWidth}))],false);
    }
    private void DrawCustomiseControls()
    {
        if(wardrobeLivePreset is {} live)
            ImGui.TextWrapped("Active Aetherloom shape: "+(live.Customise?.Name??"None")+". The controls below edit the saved Aetherform preset.");
        ImGui.TextWrapped("Use a Customise+ preset to shape the AF body and its refit target. The selected values are saved with this AF preset.");
        string current=Editing.Customise?.SourceId??"none";
        var choices=customiseChoices.Select(c=>new ChoiceOption(c.Id,c.Name)).Prepend(new("none","None")).ToList();
        if(current!="none"&&!choices.Any(c=>c.Id==current))choices.Add(new(current,Editing.Customise!.Name+" (saved)"));
        string next=ChoiceControls.Select("##customise-preset",current,choices.ToArray());
        if(next!=current)Editing.Customise=next=="none"?null:JsonSerializer.Deserialize<BodyGeometryMorph>(JsonSerializer.Serialize(customiseChoices.Single(c=>c.Id==next).Morph));
        if(Controls.ActionButton("Refresh presets"))RefreshCustomise();
        if(Editing.Customise!=null)
        {
            ImGui.SameLine();if(Controls.ActionButton("Reload values"))
            {
                RefreshCustomise();var selected=customiseChoices.FirstOrDefault(c=>c.Id==Editing.Customise.SourceId);
                if(selected!=null)Editing.Customise=JsonSerializer.Deserialize<BodyGeometryMorph>(JsonSerializer.Serialize(selected.Morph));
                else customiseStatus="The saved Customise+ preset is no longer available. Its imported values are retained.";
            }
            if(Editing.Customise is {} saved)ImGui.TextWrapped($"{saved.Bones.Count} bone instructions saved. Apply below to update the body and request matching refits.");
            ImGui.TextWrapped("Disable the same preset in Customise+ for this character so its adjustments are not applied twice.");
        }
        if(customiseChoices.Length==0)ImGui.TextWrapped("No saved Customise+ profiles or templates found.");
        if(customiseStatus.Length>0)ImGui.TextWrapped(customiseStatus);
    }
    private void ApplyWardrobeMorph(AetherPreset preset,IReadOnlyDictionary<string,string> state)
    {
        if(!state.TryGetValue("customise:preset",out var id))return;
        if(id=="none"){preset.Customise=null;return;}
        if(preset.Customise?.SourceId==id)return;
        RefreshCustomise();var choice=customiseChoices.FirstOrDefault(c=>c.Id==id)??throw new InvalidDataException("Customise+ preset is unavailable: "+id);
        preset.Customise=JsonSerializer.Deserialize<BodyGeometryMorph>(JsonSerializer.Serialize(choice.Morph));
    }
}
