using System.Text.Json;
using AetherglassUI;
using Dalamud.Bindings.ImGui;

namespace Aetherform;

public sealed partial class Plugin
{
    private readonly ShapeRuntime shapes=new();
    private int CharacterValue(Dictionary<string,string>? state,string key,int index)=>
        int.TryParse(state?.GetValueOrDefault(key),out var v)?v:objects.LocalPlayer is {} p?p.Customize[index]:-1;
    private string Family(Dictionary<string,string>? state=null)
    {
        int clan=CharacterValue(state,"$clan",4);
        return CharacterValue(state,"$race",0) switch
        {
            1 when clan==2=>"Highlander",5=>"Roegadyn",6=>clan==12?"Xaela":"Raen",7=>"Hrothgar",8=>"Viera",_=>"Midlander"
        };
    }
    private BodyConfiguration.Group? HairGroup(Dictionary<string,string>? state=null)=>
        Layout(state)!="female"?null:bodyCatalog?.Groups.FirstOrDefault(g=>g.Name.Contains("Pubes")&&g.Name.Contains(Family(state)));
    private IEnumerable<ShapeRuntime.Axis> VisibleAxes(string layout,Dictionary<string,string>? state=null)
    {
        string family=Family(state);
        foreach(var axis in ShapeRuntime.Axes(layout))
        {
            if(!axis.Surface){yield return axis;continue;}
            if(axis.Key=="surface:Skin Materials")
            {
                if(family!="Hrothgar")yield return axis with{Label="Skin finish"};
                continue;
            }
            if(layout!="female"&&axis.Key=="surface:Base textures"){yield return axis with{Label="Skin texture"};continue;}
            if(!axis.Key.Contains(family)&&!(layout!="female"&&family is "Raen" or "Xaela"&&axis.Key=="surface:Au Ra"))continue;
            yield return axis with{Label=axis.Key.Contains("SKIN DETAIL")?"Skin detail":"Muscle definition"};
        }
    }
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

        _ when axis.Key.StartsWith("breast:")=>"Chest",

        _ when axis.Surface=>"Skin",
        _=>"Pelvis"
    };
    private IEnumerable<AetherglassUI.Group> ShapeGroups(string layout,bool surfaces)
    {
        var state=Editing.Shapes;
        foreach(var group in VisibleAxes(layout).Where(x=>x.Surface==surfaces).GroupBy(Section))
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
        string layout=Layout();
        ImGui.TextUnformatted(CharacterSummary());
        if(layout==""){ImGui.TextWrapped("No supported body for this character.");return;}
        ImGui.TextWrapped("Automatic refits support vanilla tops and bottoms. Skin options are under Body detail.");
        ImGui.TextWrapped(shapes.Status.Length>0?shapes.Status:"First use downloads the runtime and "+(layout=="female"?"387 MB":"1.27 GB")+" of shape and surface files.");
        shapePage.Draw("shapes-"+layout,ShapeGroups(layout,false).ToList(),false);
    }

    private void ShapeControls(List<WardrobeControl> controls,AetherPreset preset,string layout,Dictionary<string,string> character)
    {
        var state=preset.Shapes;
        if(layout!="female")controls.RemoveAll(c=>c.Group is "Nails" or "Body detail");
        foreach(var axis in VisibleAxes(layout,character))
            controls.Add(new(ShapeRuntime.Prefix(layout)+axis.Key,axis.Label,axis.Surface?"Body detail":"Body shape","Choice",
                ShapeRuntime.Pick(state,layout,axis),axis.Choices,Section:Section(axis)));
        foreach(var axis in ShapeRuntime.Regions(state,layout))
            controls.Add(new(ShapeRuntime.Prefix(layout)+axis.Key,axis.Label,"Movement","Choice",ShapeRuntime.Pick(state,layout,axis),
                axis.Choices,ChoiceLabels:axis.Choices.ToDictionary(v=>v,ShapeRuntime.Caption),Section:"Body movement"));
        if(bank!=null&&layout=="female"&&Family(character)=="Midlander"&&CharacterValue(character,"$race",0)==4)
            foreach(int i in new[]{7,8})
            {
                var area=bank.Index.Areas[i];
                controls.Add(new("shape:motion:"+i,area.Name,"Movement","Choice",area.Values[preset.Physics[i]],area.Values,Section:"Ears and tail"));
            }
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
        var generated=shapes.Resolve(pi.GetPluginConfigDirectory(),layout,preset.Shapes,fits.ShapePython(),
            ()=>gameData.GetFile(template)?.Data??throw new FileNotFoundException(template),downloadLifetime.Token);
        if(generated==null)return null;
        var files=new Dictionary<string,string>(generated,StringComparer.OrdinalIgnoreCase);
        const string miqote="chara/human/c0801/skeleton/base/b0001/phy_c0801b0001.phyb";
        if(bank!=null&&files.TryGetValue(miqote,out var path))files[miqote]=bank.WithMiqoteMotion(path,preset.Physics);
        return files;
    }
    private (bool Testing,Aetherform.Geometry.ShapeRefit? Fit) CollectionSelection(Guid collection)
    {
        var preset=wardrobeLivePreset!=null&&collection==wardrobeLivePresetSource?wardrobeLivePreset:
            preparedFits.TryGetValue(collection,out var restored)?restored:
            profiles.Presets.Assignments.GetValueOrDefault(collection) is {} id?profiles.Presets.Items.GetValueOrDefault(id):null;
        if(preset==null)return (false,null);
        return (true,SelectedFit(preset,Layout()));
    }
    private readonly Dictionary<string,Dictionary<string,string>> bindingSources=new();
    private Aetherform.Geometry.ShapeRefit? SelectedFit(AetherPreset preset,string layout,Dictionary<string,string>? state=null)
    {
        var files=ShapeFiles(preset,layout);
        if(files==null)return null;
        var path=files.First(p=>p.Key.EndsWith("_top.mdl",StringComparison.Ordinal)).Value;
        var fit=new Aetherform.Geometry.ShapeRefit(layout,Path.GetDirectoryName(path)!,preset.Customise);
        if(layout!="female"||preset.Customise==null||bindingFolder=="")return fit;
        int race=CharacterValue(state,"$race",0),clan=CharacterValue(state,"$clan",4);
        if(race<1||clan<1)return fit;
        ushort code=VanillaToAetherform.Race((byte)race,(byte)clan);
        string key=JsonSerializer.Serialize(preset.Body);
        if(!bindingSources.TryGetValue(key,out var sources))
        {
            if(bindingSources.Count>=32)bindingSources.Clear();
            sources=ManagedBody.Resolve(CachedCatalogue(bindingFolder),preset.Body,BodyVariantCount).Paths(bindingFolder);
            bindingSources[key]=sources;
        }
        string game=$"chara/human/c{code:D4}/skeleton/base/b0001/skl_c{code:D4}b0001.sklb";
        return sources.TryGetValue(game,out var rig)&&Path.IsPathFullyQualified(rig)
            ?fit with{BindingSource=rig,BindingRace=code,
                HandSource=sources.GetValueOrDefault(fit.Bare("_glv")),
                FootSource=sources.GetValueOrDefault(fit.Bare("_sho"))}:fit;
    }
}
