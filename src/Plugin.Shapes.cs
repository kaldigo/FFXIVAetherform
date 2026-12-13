using System.Text.Json;
using AetherglassUI;
using Dalamud.Bindings.ImGui;

namespace Aetherform;

public sealed partial class Plugin
{
    private readonly ShapeRuntime shapes=new();
    private static readonly string[] Modes=["Current","Aetherform testing"];
    private string Layout(Dictionary<string,string>? state=null)
    {
        var player=objects.LocalPlayer;
        int Read(string key,int index)=>int.TryParse(state?.GetValueOrDefault(key),out int value)?value:player==null?-1:player.Customize[index];
        return ShapeRuntime.Layout(Read("$race",0),Read("$gender",1),Read("$clan",4));
    }
    private string CharacterSummary()
    {
        var p=objects.LocalPlayer;
        if(p==null)return "Waiting for a character.";
        string[] races=["Unknown","Hyur","Elezen","Lalafell","Miqo'te","Roegadyn","Au Ra","Hrothgar","Viera"];
        return (races.ElementAtOrDefault(p.Customize[0])??"Unknown")+" · "+(p.Customize[1]==1?"Female":"Male")+(Layout()=="highlander"?" · Highlander":"");
    }
    private readonly SettingsPage shapePage=new();
    private static string Section(ShapeRuntime.Axis axis)=>axis.Key switch
    {
        "preset"=>"Starting shape",
        "regions:chest" or "regions:nipples" or "regions:nipple_size" or "regions:areola" or "choice:Pectoral fullness"=>"Chest",
        "regions:waist" or "regions:stomach" or "regions:buff" or "choice:Muscle mass" or "choice:Muscle definition" or "choice:Torso frame" or "choice:Waist width" or "choice:Stomach"=>"Torso",
        "regions:hip_width" or "regions:hip_dips" or "regions:butt_size" or "regions:butt_contour" or "regions:thighs" or "regions:shins" or "choice:Butt size"=>"Hips and legs",
        "surface:Skin Materials" or "surface:Base textures"=>"Skin materials",
        _ when axis.Key.StartsWith("breast:")=>"Chest",
        _ when axis.Key.StartsWith("surface:Muscle")||axis.Key=="surface:Hrothgar"=>"Muscle definition",
        _ when axis.Surface=>"Skin detail by race",
        _=>"Pelvis"
    };
    private IEnumerable<AetherglassUI.Group> ShapeGroups(string layout,bool surfaces)
    {
        var state=Editing.Shapes;
        foreach(var group in ShapeRuntime.Axes(layout).Where(x=>x.Surface==surfaces).GroupBy(Section))
        {
            var settings=group.Select(axis=>new Setting(axis.Key,axis.Label.Replace(" - SKIN DETAIL","").Replace("Muscle - ",""),()=>
            {
                string key=ShapeRuntime.Prefix(layout)+axis.Key;
                string value=ShapeRuntime.Pick(state,layout,axis);
                var options=axis.Choices.Select(o=>new ChoiceOption(o,o)).ToArray();
                string next=ChoiceControls.Select("##value",value,options);
                if(next!=value)state[key]=next;
            })).ToArray();
            yield return new("shape-"+group.Key,group.Key,new Topic(group.Key,settings));
        }
    }
    private void DrawShapes()
    {
        var state=Editing.Shapes;
        string layout=Layout();
        ImGui.TextUnformatted(CharacterSummary());
        string value=state.GetValueOrDefault("shape:mode","Current");
        var modes=Modes.Select(o=>new ChoiceOption(o,o=="Current"?"Current body":layout=="female"?"Aetherform Female (testing)":layout==""?"Testing unavailable":"Aetherform Male (testing)")).ToArray();
        string next=ChoiceControls.Select("##body-system",value,modes);
        if(next!=value&&(layout!=""||next=="Current"))state["shape:mode"]=next;
        if(!ShapeRuntime.Enabled(state)){bodyEditor.Draw(bodyCatalog!,Editing.Body);return;}
        if(layout==""){ImGui.TextWrapped("No testing body for this character.");return;}
        ImGui.TextWrapped("Automatic refits support vanilla tops and bottoms. Skin options are under Body detail.");
        ImGui.TextWrapped(shapes.Status.Length>0?shapes.Status:"First use downloads the runtime and "+(layout=="female"?"387 MB":"1.27 GB")+" of shape and surface files.");
        shapePage.Draw("shapes-"+layout,ShapeGroups(layout,false).ToList(),false);
    }

    private void ShapeControls(List<WardrobeControl> controls,AetherPreset preset,string layout)
    {
        var state=preset.Shapes;
        if(layout==""&&!ShapeRuntime.Enabled(state))return;
        if(ShapeRuntime.Enabled(state))
        {
            controls.RemoveAll(c=>(layout!="female"&&(c.Group=="Nails"||c.Group=="Body detail"))||c.Group=="Body shape"||c.Key=="body:Skin Materials"||c.Key.Contains("SKIN DETAIL")||c.Key.StartsWith("body:Muscle -"));
            foreach(var axis in ShapeRuntime.Axes(layout))
                controls.Add(new(ShapeRuntime.Prefix(layout)+axis.Key,axis.Label,axis.Surface?"Body detail":"Body shape","Choice",ShapeRuntime.Pick(state,layout,axis),axis.Choices));
        }
        controls.Insert(0,new("shape:mode","Body system","Body shape","Choice",state.GetValueOrDefault("shape:mode","Current"),Modes));
    }
    private static void ActivateLayout(ManagedBody.Resolved resolved,string layout)
    {
        if(layout!="highlander")return;
        var edits=resolved.Data["Manipulations"]!.AsArray();
        foreach(var mod in Aetherform.Geometry.ShapeRefit.BodyAvailability())
        {
            var node=JsonSerializer.SerializeToNode(mod)!;
            var target=node["Manipulation"]!;
            for(int i=edits.Count-1;i>=0;i--)
                if(edits[i]?["Type"]?.ToString()=="Eqdp"&&edits[i]?["Manipulation"] is {} prior&&
                    new[]{"Gender","Race","SetId","Slot"}.All(key=>prior[key]?.ToString()==target[key]?.ToString()))edits.RemoveAt(i);
            edits.Add(node);
        }
    }
    private Dictionary<string,string>? ShapeFiles(AetherPreset preset,string layout)
    {
        if(layout=="")return null;
        const string template="chara/equipment/e0000/model/c0101e0000_top.mdl";
        return shapes.Resolve(pi.GetPluginConfigDirectory(),layout,preset.Shapes,fits.ShapePython(),
            ()=>gameData.GetFile(template)?.Data??throw new FileNotFoundException(template),downloadLifetime.Token);
    }
    private (bool Testing,Aetherform.Geometry.ShapeRefit? Fit) CollectionSelection(Guid collection)
    {
        var preset=wardrobeLivePreset!=null&&collection==wardrobeLivePresetSource?wardrobeLivePreset:
            profiles.Presets.Assignments.GetValueOrDefault(collection) is {} id?profiles.Presets.Items.GetValueOrDefault(id):null;
        if(preset==null||!ShapeRuntime.Enabled(preset.Shapes))return (false,null);
        return (true,SelectedFit(preset,Layout()));
    }
    private Aetherform.Geometry.ShapeRefit? SelectedFit(AetherPreset preset,string layout)
    {
        var files=ShapeFiles(preset,layout);
        if(files==null)return null;
        var path=files.First(p=>p.Key.EndsWith("_top.mdl",StringComparison.Ordinal)).Value;
        return new(layout,Path.GetDirectoryName(path)!,preset.Customise);
    }
}
