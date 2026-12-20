using System.Numerics;
using AetherglassUI;
using Dalamud.Bindings.ImGui;

namespace Aetherform;

public sealed partial class Plugin
{
    private readonly WindowShell shell=new();

    private readonly SettingsPage detailsPage=new();
    private readonly SettingsPage physicsPage=new();
    private readonly SettingsPage installationPage=new();
    private bool visible;
    private string presetError="";
    private string presetErrorDetails="";
    private string presetName="";
    private Guid? pendingPreset;
    private bool removingPreset;
    private Guid? removalReplacement;

    private void Draw()
    {
        if(!visible)return;
        ImGui.SetNextWindowSize(new Vector2(720,760),ImGuiCond.FirstUseEver);
        ImGui.SetNextWindowSizeConstraints(new Vector2(460,460),new Vector2(float.MaxValue));
        WindowShell.PushHostStyle();
        try
        {
            bool open=ImGui.Begin("Aetherform###AetherformMain",ref visible,WindowShell.HostFlags);
            try
            {
                if(!open)return;
                shell.Dock=DrawPresetFooter;shell.DockHeight=PresetFooter.Height(ImGui.GetWindowWidth()/(ImGui.GetTextLineHeight()/16f)-32);
                bool managed=AetherloomAvailable();
                shell.BackdropSampler=!managed&&shell.Selected=="overlays"?OverlayBackdrop:null;
                shell.Draw("Aetherform",managed?"Edit appearance in Aetherloom":"",Pages(managed),DrawHeaderMark);
                DrawPresetPrompts();
            }
            finally{ImGui.End();}
        }
        catch(Exception ex){Report(ex);}
        finally{WindowShell.PopHostStyle();}
    }
    // Aetherloom registers this for the window lifetime, even without a live outfit.
    private Dalamud.Plugin.Ipc.ICallGateSubscriber<string>? loomLibrary;
    private bool AetherloomAvailable()
        =>(loomLibrary??=pi.GetIpcSubscriber<string>("Aetherloom.RefitLibrary.V1")).HasFunction;

    private Destination[] Pages(bool managed)
    {
        var installation=new Destination("refits","Installation & refits","",()=>DrawInstallation(managed)){DrawIcon=PageIcons.For(PageIcon.Refits)};
        if(managed)return [installation];
        return [
            new Destination("body","Body","",DrawBody){DrawIcon=PageIcons.For(PageIcon.Body)},
            new Destination("details","Body detail","",DrawDetails){DrawIcon=PageIcons.For(PageIcon.Details)},
            new Destination("overlays","Overlays","",DrawOverlays){DrawIcon=DrawOverlayIcon},
            new Destination("physics","Physics","",DrawPhysics){DrawIcon=PageIcons.For(PageIcon.Physics)},
            new Destination("integrations","Integrations","",DrawIntegrations){DrawIcon=PageIcons.For(PageIcon.Integrations)},
            installation
        ];
    }
    private void DrawHeaderMark(Vector2 position,float size)
    {
        var texture=textures.GetFromManifestResource(typeof(Plugin).Assembly,"Aetherform.mark.png").GetWrapOrDefault();
        if(texture!=null)ImGui.GetWindowDrawList().AddImage(texture.Handle,position,position+new Vector2(size),new Vector2(.10f),new Vector2(.90f));
    }
    private bool Ready()
    {
        if(editBook!=null&&bodyCatalog!=null)return true;
        ImGui.TextWrapped("Install the Aetherform body on Installation & refits to configure presets.");
        if(status.Length>0)ImGui.TextWrapped(status);return false;
    }
    private void DrawPresetFooter()
    {
        if(editBook==null){ImGui.TextWrapped(status.Length==0?"Loading Aetherform…":status);return;}
        PresetFooter.Draw(new(editBook.Selected.ToString(),editBook.Items.Values.Select(p=>new ChoiceOption(p.Id.ToString(),p.Name)).ToArray(),Changes,
            value=>{var id=Guid.Parse(value);if(Changes>0)pendingPreset=id;else SelectPreset(id);},()=>ApplyPresets(),DiscardPreset){Busy=Busy||body==null||stagedPreset!=null});
    }
    private void DrawPresetPrompts()
    {
        if(!string.IsNullOrEmpty(presetError))ImGui.OpenPopup("Aetherform could not apply changes");
        if(ImGui.BeginPopupModal("Aetherform could not apply changes",ImGuiWindowFlags.AlwaysAutoResize))
        {
            try
            {
                ImGui.PushTextWrapPos(ImGui.GetCursorPosX()+420);ImGui.TextWrapped(presetError);ImGui.PopTextWrapPos();
                if(Controls.ActionButton("Copy error details"))ImGui.SetClipboardText(presetErrorDetails);
                ImGui.SameLine();
                if(Controls.ActionButton("Close")){presetError="";presetErrorDetails="";ImGui.CloseCurrentPopup();}
            }
            finally{ImGui.EndPopup();}
        }
        if(pendingPreset.HasValue)ImGui.OpenPopup("Unsaved preset changes");
        if(ImGui.BeginPopupModal("Unsaved preset changes",ImGuiWindowFlags.AlwaysAutoResize))
        {
            try
            {
                ImGui.TextUnformatted("Apply or discard your changes before switching presets.");
                if(Controls.ActionButton("Apply and switch"))
                {
                    var result=ApplyAndSwitch(pendingPreset!.Value);
                    if(result!=ApplyResult.Blocked){pendingPreset=null;ImGui.CloseCurrentPopup();}
                }
                ImGui.SameLine();if(Controls.ActionButton("Discard and switch")){var id=pendingPreset!.Value;DiscardPreset();SelectPreset(id);pendingPreset=null;ImGui.CloseCurrentPopup();}
                ImGui.SameLine();if(Controls.ActionButton("Cancel")){pendingPreset=null;ImGui.CloseCurrentPopup();}
            }
            finally{ImGui.EndPopup();}
        }
        if(removingPreset)ImGui.OpenPopup("Remove preset");
        if(ImGui.BeginPopupModal("Remove preset",ImGuiWindowFlags.AlwaysAutoResize))
        {
            try
            {
                ImGui.TextUnformatted("Reassign collections using this preset:");
                var options=new[]{new ChoiceOption("disabled","Disabled")}.Concat(editBook!.Items.Values.Where(p=>p.Id!=editBook.Selected).Select(p=>new ChoiceOption(p.Id.ToString(),p.Name))).ToArray();
                string value=ChoiceControls.Select("##reassign",removalReplacement?.ToString()??"disabled",options);removalReplacement=Guid.TryParse(value,out var id)?id:null;
                if(Controls.ActionButton("Remove")){editBook.Remove(editBook.Selected,removalReplacement);SelectPreset(editBook.Selected);removingPreset=false;ImGui.CloseCurrentPopup();}
                ImGui.SameLine();if(Controls.ActionButton("Cancel")){removingPreset=false;ImGui.CloseCurrentPopup();}
            }
            finally{ImGui.EndPopup();}
        }
    }
    private void DrawBody()
    {
        if(!Ready())return;
        DrawShapes();
    }
    private static string Pick(Dictionary<string,List<string>> choices,string group)=>choices.GetValueOrDefault(group)?.FirstOrDefault()??"";
    private void DrawDetails()
    {
        if(!Ready())return;
        var choices=Editing.Body;
        Setting Control(BodyConfiguration.Group group,string label)=>new(group.Name,label,()=>
        {
            if(group.Multiple)
            {
                foreach(string option in group.Options){bool value=choices[group.Name].Contains(option);if(ImGui.Checkbox(BodySelection.Clean(option),ref value)){if(value)choices[group.Name].Add(option);else choices[group.Name].Remove(option);}}
            }
            else choices[group.Name]=[ChoiceControls.Select("##choice",Pick(choices,group.Name),group.Options.Select(o=>new ChoiceOption(o,BodySelection.Clean(o))).ToArray())];
        });
        var groups=new List<AetherglassUI.Group>();
        groups.AddRange(ShapeGroups(Layout(),true));
        if(Layout()!="female"){AppearanceGroups(groups);detailsPage.Draw("male-detail",groups,false);return;}
        if(HairGroup() is {} hair)
            groups.Add(new("hair","Body hair",new Topic("Style",Control(hair,"Body hair"))));
        var nails=new List<Setting>();
        if(BodySelection.Options(bodyCatalog!,"Hands").Length>1)nails.Add(new("nail-shape","Nail shape",()=>
        {
            string current=BodySelection.Pick(choices,"Hands");string next=ChoiceControls.Select("##shape",current,BodySelection.Options(bodyCatalog!,"Hands").Select(o=>new ChoiceOption(o,BodySelection.Clean(o).Replace(" Nails",""))).ToArray());if(next!=current)BodySelection.Set(bodyCatalog!,choices,"Hands",next);
        }));
        foreach(bool finger in new[]{true,false})
        {
            string prefix=finger?"Fingernail Options":"Toenail Options",label=finger?"fingernails":"toenails";
            var paintGroups=bodyCatalog!.Groups.Where(g=>g.Name.StartsWith(prefix,StringComparison.Ordinal)).ToArray();
            if(paintGroups.Length==0)continue;
            bool painted=paintGroups.All(g=>choices[g.Name].Contains("Painted Nails"));
            nails.Add(new(prefix,"Painted "+label,()=>
            {
                bool value=paintGroups.All(g=>choices[g.Name].Contains("Painted Nails"));
                if(ImGui.Checkbox("##painted",ref value))foreach(var g in paintGroups){choices[g.Name].Remove("Painted Nails");if(value)choices[g.Name].Add("Painted Nails");}
            }));
            if(painted)nails.Add(new(prefix+"-color","Colors",()=>
            {
                var color=Editing.Nails;var result=ChoiceControls.ColorPair(prefix,Color(finger?color.Finger1:color.Toe1),Color(finger?color.Finger2:color.Toe2));
                if(finger){color.Finger1=Hex(result.First);color.Finger2=Hex(result.Second);}else{color.Toe1=Hex(result.First);color.Toe2=Hex(result.Second);}
            }));
        }
        if(nails.Count>0)groups.Add(new("nails","Nails",new Topic("Nails",nails.ToArray())));
        AppearanceGroups(groups);
        detailsPage.Draw("body-detail",groups,false);
    }
    private static Vector3 Color(string value)=>new(Convert.ToInt32(value.Substring(1,2),16)/255f,Convert.ToInt32(value.Substring(3,2),16)/255f,Convert.ToInt32(value.Substring(5,2),16)/255f);
    private static string Hex(Vector3 color)=>$"#{(int)MathF.Round(Math.Clamp(color.X,0,1)*255):X2}{(int)MathF.Round(Math.Clamp(color.Y,0,1)*255):X2}{(int)MathF.Round(Math.Clamp(color.Z,0,1)*255):X2}";
    private void DrawPhysics()
    {
        if(!Ready()||bank==null)return;
        string layout=Layout();
        if(layout==""){ImGui.TextWrapped("No supported body for this character.");return;}
        var state=Editing.Shapes;
        var rows=ShapeRuntime.Regions(state,layout).Select(axis=>new Setting(axis.Key,axis.Label,()=>
        {
            string value=ShapeRuntime.Pick(state,layout,axis);
            var options=axis.Choices.Select(v=>new ChoiceOption(v,ShapeRuntime.Caption(v))).ToArray();
            string next=ChoiceControls.Select("##motion",value,options);
            if(next!=value)state[ShapeRuntime.Prefix(layout)+axis.Key]=next;
        })).ToArray();
        var groups=new List<AetherglassUI.Group>{new("motion","Body movement",new Topic("Movement",rows))};
        if(layout=="female"&&CharacterValue(null,"$race",0)==4)
        {
            var earsTail=new[]{7,8}.Select(i=>new Setting("motion"+i,bank.Index.Areas[i].Name,()=>
            {
                var values=bank.Index.Areas[i].Values;
                var value=Controls.Choice("##choice",values[Editing.Physics[i]],values);
                Editing.Physics[i]=Array.IndexOf(values,value);
            })).ToArray();
            groups.Add(new("ears-tail","Ears and tail",new Topic("Motion",earsTail)));
        }
        groups.Add(new("defaults","Defaults",new Topic("Defaults",new Setting("restore","Restore body movement",()=>
        {
            if(Controls.ActionButton("Load body defaults"))
                foreach(var axis in ShapeRuntime.Regions(state,layout).ToArray())state.Remove(ShapeRuntime.Prefix(layout)+axis.Key);
        }))));
        physicsPage.Draw("physics-settings",groups,false);
    }
    private void DrawInstallation(bool managed)
    {
        var setup=new List<Setting>
        {
            new("version","Installed body",()=>ImGui.TextWrapped(installedBodyVersion??"Not installed"),Detail:"Older body files update automatically.")
        };
        setup.Add(new("skin-rendering","Saved skin",BakingControl,Detail:"Your saved skin is baked by default. Enable this fallback to use the shader for yourself. Previews and other collections use the shader."));
        if(!managed)setup.Add(new("prepared","Generated appearance",()=>
        {
            if(preparation!=null)
            {
                if(ImGui.Button("Cancel preparation"))CancelPreparation();
            }
            else if(ImGui.Button("Prepare assigned appearance"))
            {
                try
                {
                    var id=WardrobeSource();
                    if(profiles.Presets.Assignments.GetValueOrDefault(id)==null)throw new InvalidOperationException("Assign an Aetherform preset first.");
                    StartPreparation(id,[new()],false,true);
                }
                catch(Exception ex){preparationStatus=ex.Message;}
            }
            if(preparationStatus.Length>0)ImGui.TextWrapped(preparationStatus);
        }));
        if(managed&&preparationStatus.Length>0)setup.Add(new("preparation-status","Appearance preparation",()=>ImGui.TextWrapped(preparationStatus)));
        if(bodyReleaseCheck!=null||bodyNeedsUpdate)setup.Add(new("update-status","Body update",()=>ImGui.TextWrapped(bodyReleaseCheck!=null?"Checking for updates…":"Available: "+bodyRelease.Version)));
        if(body==null&&collections.Count>0)setup.Add(new("install-target","Initial collection",()=>
        {
            string value=ChoiceControls.Select("##collection",selected.ToString(),collections.Where(p=>p.Key!=Guid.Empty).Select(p=>new ChoiceOption(p.Key.ToString(),p.Value)).ToArray());if(Guid.TryParse(value,out var id))selected=id;
        }));
        if(body==null||bodyNeedsUpdate)setup.Add(new("install","Body installation",()=>{if(Controls.ActionButton(bodyNeedsUpdate?"Update installed body":"Install body"))Install();})
        {DisabledReason=()=>Busy?"Preparing body files…":selected==Guid.Empty?"Choose an initial collection.":null});
        if(status.Length>0)setup.Add(new("status","Status",()=>ImGui.TextWrapped(status)));
        var groups=new List<AetherglassUI.Group>{new("installation","Body installation",new Topic("Setup",setup.ToArray()))};
        if(editBook!=null)
        {
            groups.Add(new("presets","Presets",new Topic("Manage",
                new Setting("preset-name","Preset name",()=>Controls.Text(ref presetName,64)),
                new Setting("preset-actions","Manage presets",()=>
                {
                    bool validName=!string.IsNullOrWhiteSpace(presetName)&&!editBook.Items.Values.Any(p=>p.Name.Equals(presetName.Trim(),StringComparison.OrdinalIgnoreCase));
                    PageControls.Toolbar(
                        new("add",65,()=>{ImGui.BeginDisabled(!validName);try{if(Controls.ActionButton("Add")){var preset=editBook.Add(presetName);preset.Body=bodyCatalog!.Migrate(new Dictionary<string,List<string>>()).Choices;preset.Physics=bank!.Defaults;SelectPreset(preset.Id);presetName="";}}finally{ImGui.EndDisabled();}}),
                        new("copy",65,()=>{ImGui.BeginDisabled(!validName);try{if(Controls.ActionButton("Copy")){var preset=editBook.Add(presetName,Editing);SelectPreset(preset.Id);presetName="";}}finally{ImGui.EndDisabled();}}),
                        new("remove",80,()=>{ImGui.BeginDisabled(editBook.Items.Count<2);try{if(Controls.ActionButton("Remove")){removingPreset=true;removalReplacement=null;}}finally{ImGui.EndDisabled();}}));
                }))));
            var options=new[]{new ChoiceOption("disabled","Disabled")}.Concat(editBook.Items.Values.Select(p=>new ChoiceOption(p.Id.ToString(),p.Name))).ToArray();
            var assignments=collections.Where(p=>p.Key!=Guid.Empty).OrderBy(p=>p.Value).Select(pair=>new Setting("assignment-"+pair.Key,pair.Value,()=>
            {
                string next=ChoiceControls.Select("##preset",editBook.Assignments.GetValueOrDefault(pair.Key)?.ToString()??"disabled",options);editBook.Assignments[pair.Key]=Guid.TryParse(next,out var value)?value:null;
            })).ToArray();
            if(assignments.Length>0)groups.Add(new("collections","Collections",new Topic("Assignments",assignments)));
        }
        var queue=fits.Queue;
        var queueRows=new List<Setting>();
        if(editBook!=null)queueRows.Add(new("refits-enabled","Refit gear on equip",()=>{bool value=Editing.Refits;if(ImGui.Checkbox("##enabled",ref value))Editing.Refits=value;},Detail:"For collections using the selected preset."));
        if(editBook!=null)queueRows.Add(new("refit-library","Refit Aetherloom designs for all appearances",()=>{
            bool value=Editing.LibraryRefits;
            ImGui.BeginDisabled(!Editing.Refits);
            if(ImGui.Checkbox("##library-refits",ref value))Editing.LibraryRefits=value;
            ImGui.EndDisabled();
        },Detail:"When idle, prepare supported body and leg gear for each saved appearance. Equipped gear takes priority."));
        if(fits.LibraryStatus.Length>0)queueRows.Add(new("library-progress","Aetherloom",()=>ImGui.TextWrapped(fits.LibraryStatus)));
        queueRows.Add(new("processing","Processing",()=>ImGui.TextWrapped(queue.Active?.Name??"No refit processing")));
        if(queue.Detail.Length>0)queueRows.Add(new("progress","Progress",()=>ImGui.TextWrapped(queue.Detail)));
        queueRows.Add(new("queued-count","Queued refits",()=>ImGui.TextUnformatted(queue.Waiting.Length.ToString())));
        foreach(var entry in queue.Waiting)queueRows.Add(new("queued-"+entry.Key,"Queued item",()=>ImGui.TextWrapped(entry.Name)));
        if(fits.Status.Length>0)queueRows.Add(new("refit-status","Status",()=>ImGui.TextWrapped(fits.Status)));
        if(fits.HasDeclined)queueRows.Add(new("retry-declined","Declined fits",()=>{if(Controls.ActionButton("Retry declined fits")){fits.Reset();nextPoll=0;}},Detail:"Retries equipped gear using the currently applied shape. Fit safety checks still apply."));
        groups.Add(new("queue","Refit queue",new Topic("Queue",queueRows.ToArray())));
        if(editBook!=null)groups.Add(new("advanced","Advanced refit settings",new Topic("Priority",new Setting("priority","Minimum generated refit priority",()=>{int priority=editBook.RefitPriority;if(ImGui.InputInt("##priority",ref priority))editBook.RefitPriority=priority;}))));
        if(bodyMigrationNotes.Length>0)groups.Add(new("migration","Migrated choices",new Topic("Changes",bodyMigrationNotes.Select((note,index)=>new Setting("note-"+index,"Change "+(index+1),()=>ImGui.TextWrapped(note))).ToArray())));
        installationPage.Draw("installation-settings",groups,false);
    }
}
