using System.Numerics;
using AetherglassUI;
using Dalamud.Bindings.ImGui;

namespace Aetherform;

public sealed partial class Plugin
{
    private readonly WindowShell shell=new();
    private readonly BodyEditor bodyEditor=new();
    private readonly SettingsPage detailsPage=new();
    private readonly SettingsPage physicsPage=new();
    private readonly SettingsPage installationPage=new();
    private readonly SettingsPage integrationsPage=new();
    private bool visible;
    private string presetError="";
    private string presetName="";
    private string detailRace="";
    private Guid? pendingPreset;
    private bool removingPreset;
    private Guid? removalReplacement;
    private readonly Dictionary<string,string> integrationLinks=[];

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
                shell.Draw("Aetherform","",[
                    new Destination("body","Body","",DrawBody){DrawIcon=PageIcons.For(PageIcon.Body)},
                    new Destination("details","Body detail","",DrawDetails){DrawIcon=PageIcons.For(PageIcon.Details)},
                    new Destination("physics","Physics","",DrawPhysics){DrawIcon=PageIcons.For(PageIcon.Physics)},
                    new Destination("refits","Installation & refits","",DrawInstallation){DrawIcon=PageIcons.For(PageIcon.Refits)},
                    new Destination("integrations","Integrations","",DrawIntegrations){DrawIcon=PageIcons.For(PageIcon.Integrations)}
                ],DrawHeaderMark);
                DrawPresetPrompts();
            }
            finally{ImGui.End();}
        }
        catch(Exception ex){Report(ex);}
        finally{WindowShell.PopHostStyle();}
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
            value=>{var id=Guid.Parse(value);if(Changes>0)pendingPreset=id;else SelectPreset(id);},ApplyPresets,DiscardPreset){Busy=Busy||body==null});
    }
    private void DrawPresetPrompts()
    {
        if(!string.IsNullOrEmpty(presetError))ImGui.OpenPopup("Aetherform could not apply changes");
        if(ImGui.BeginPopupModal("Aetherform could not apply changes",ImGuiWindowFlags.AlwaysAutoResize))
        {
            try
            {
                ImGui.PushTextWrapPos(ImGui.GetCursorPosX()+420);ImGui.TextWrapped(presetError);ImGui.PopTextWrapPos();
                if(Controls.ActionButton("Close")){presetError="";ImGui.CloseCurrentPopup();}
            }
            finally{ImGui.EndPopup();}
        }
        if(pendingPreset.HasValue)ImGui.OpenPopup("Unsaved preset changes");
        if(ImGui.BeginPopupModal("Unsaved preset changes",ImGuiWindowFlags.AlwaysAutoResize))
        {
            try
            {
                ImGui.TextUnformatted("Apply or discard your changes before switching presets.");
                if(Controls.ActionButton("Apply and switch")){var id=pendingPreset!.Value;ApplyPresets();SelectPreset(id);pendingPreset=null;ImGui.CloseCurrentPopup();}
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
        bodyEditor.Draw(bodyCatalog!,Editing.Body);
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
        var hair=bodyCatalog!.Groups.Where(g=>g.Name.Contains("Pubes",StringComparison.OrdinalIgnoreCase)).ToArray();
        if(hair.Length>0)
        {
            if(!hair.Any(g=>g.Name==detailRace))detailRace=hair[0].Name;
            groups.Add(new("hair","Body hair",new Topic("Hair",
                new Setting("race","Race",()=>detailRace=ChoiceControls.Select("##race",detailRace,hair.Select(g=>new ChoiceOption(g.Name,g.Name.Replace("Pubes - ","").Replace(" Pubes",""))).ToArray())),
                new Setting("hair-style","Style",()=>Control(hair.Single(g=>g.Name==detailRace),"Style").Draw()))));
        }
        var materials=bodyCatalog.Groups.Where(g=>g.Name is "Skin Materials" or "Fur Materials").Select(g=>Control(g,g.Name=="Skin Materials"?"Skin":"Fur")).ToArray();
        if(materials.Length>0)groups.Add(new("materials","Materials",new Topic("Materials",materials)));
        var nails=new List<Setting>();
        if(BodySelection.Options(bodyCatalog,"Hands").Length>1)nails.Add(new("nail-shape","Nail shape",()=>
        {
            string current=BodySelection.Pick(choices,"Hands");string next=ChoiceControls.Select("##shape",current,BodySelection.Options(bodyCatalog,"Hands").Select(o=>new ChoiceOption(o,BodySelection.Clean(o).Replace(" Nails",""))).ToArray());if(next!=current)BodySelection.Set(bodyCatalog,choices,"Hands",next);
        }));
        foreach(bool finger in new[]{true,false})
        {
            string prefix=finger?"Fingernail Options":"Toenail Options",label=finger?"fingernails":"toenails";
            var paintGroups=bodyCatalog.Groups.Where(g=>g.Name.StartsWith(prefix,StringComparison.Ordinal)).ToArray();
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
        foreach(string id in IntegrationIds.All)
        {
            var integration=Editing.Integration(id);if(!integration.Managed)continue;
            var rows=new List<Setting>{new(id+"-enable","Enabled",()=>{bool value=integration.Enabled;if(ImGui.Checkbox("##enabled",ref value))integration.Enabled=value;})};
            if(integration.Enabled)
            {
                var mod=LinkedMod(id,integration);
                rows.Add(new(id+"-choice",id==IntegrationIds.Stripe?"Selection":"Ear tips",()=>
                {
                    if(mod==null){ImGui.TextWrapped("Link an installed mod on Integrations.");return;}
                    var options=mod.Groups.GetValueOrDefault(IntegrationGroup(id))??[];
                    integration.Choice=ChoiceControls.Select("##option",integration.Choice,options.Select(o=>new ChoiceOption(o,o)).ToArray());
                }));
            }
            groups.Add(new(id,IntegrationIds.Name(id),new Topic("Appearance",rows.ToArray())));
        }
        detailsPage.Draw("body-detail",groups,false);
    }
    private static Vector3 Color(string value)=>new(Convert.ToInt32(value.Substring(1,2),16)/255f,Convert.ToInt32(value.Substring(3,2),16)/255f,Convert.ToInt32(value.Substring(5,2),16)/255f);
    private static string Hex(Vector3 color)=>$"#{(int)MathF.Round(Math.Clamp(color.X,0,1)*255):X2}{(int)MathF.Round(Math.Clamp(color.Y,0,1)*255):X2}{(int)MathF.Round(Math.Clamp(color.Z,0,1)*255):X2}";
    private void DrawPhysics()
    {
        if(!Ready()||bank==null)return;
        draft=Editing.Physics;
        var chest=new List<Setting>();var bodyPhysics=new List<Setting>();var earsTail=new List<Setting>();
        for(int i=0;i<bank.Index.Areas.Length;i++)
        {
            int index=i;var area=bank.Index.Areas[i];
            if(i==0&&bank.HasMotion)
            {
                var style=bank.ChestStyles.Single(s=>s.Indices.Contains(draft[0]));
                chest.Add(new("chest","Chest",()=>
                {
                    string name=Controls.Choice("##style",style.Name,bank.ChestStyles.Select(s=>s.Name).ToArray());
                    if(name!=style.Name){style=bank.ChestStyles.Single(s=>s.Name==name);draft[0]=style.Indices[Math.Max(0,Array.IndexOf(style.Variations,"Standard"))];}
                }));
                if(style.Indices.Length>1)chest.Add(new("variation","Chest variation",()=>
                {
                    int j=Array.IndexOf(style.Indices,draft[0]);string value=Controls.Choice("##variation",style.Variations[j],style.Variations);draft[0]=style.Indices[Array.IndexOf(style.Variations,value)];
                }));
                continue;
            }
            var row=new Setting(area.Name,area.Name,()=>{var value=Controls.Choice("##choice",area.Values[draft[index]],area.Values);draft[index]=Array.IndexOf(area.Values,value);});
            if(i<3)chest.Add(row);
            else if(area.Name.Contains("ear",StringComparison.OrdinalIgnoreCase)||area.Name.Contains("tail",StringComparison.OrdinalIgnoreCase))earsTail.Add(row);
            else bodyPhysics.Add(row);
        }
        var groups=new List<AetherglassUI.Group>();
        if(chest.Count>0)groups.Add(new("chest","Chest",new Topic("Motion",chest.ToArray())));
        if(bodyPhysics.Count>0)groups.Add(new("body","Body physics",new Topic("Motion",bodyPhysics.ToArray())));
        if(earsTail.Count>0)groups.Add(new("ears-tail","Ears and tail",new Topic("Motion",earsTail.ToArray())));
        groups.Add(new("defaults","Defaults",new Topic("Defaults",new Setting("restore","Restore physics",()=>{if(Controls.ActionButton("Load body defaults"))Editing.Physics=bank.Defaults;}))));
        physicsPage.Draw("physics-settings",groups,false);
    }
    private void DrawInstallation()
    {
        var setup=new List<Setting>
        {
            new("version","Installed body",()=>ImGui.TextWrapped(installedBodyVersion??"Not installed"),Detail:"Older body files update automatically.")
        };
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
                        new("add",65,()=>{ImGui.BeginDisabled(!validName);try{if(Controls.ActionButton("Add")){var preset=editBook.Add(presetName);preset.Body=bodyCatalog!.Migrate(new Dictionary<string,List<string>>()).Choices;preset.Physics=bank!.Defaults;foreach(string id in IntegrationIds.All)preset.Integration(id);SelectPreset(preset.Id);presetName="";}}finally{ImGui.EndDisabled();}}),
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
        queueRows.Add(new("processing","Processing",()=>ImGui.TextWrapped(queue.Active?.Name??"No refit processing")));
        if(queue.Detail.Length>0)queueRows.Add(new("progress","Progress",()=>ImGui.TextWrapped(queue.Detail)));
        queueRows.Add(new("queued-count","Queued refits",()=>ImGui.TextUnformatted(queue.Waiting.Length.ToString())));
        foreach(var entry in queue.Waiting)queueRows.Add(new("queued-"+entry.Key,"Queued item",()=>ImGui.TextWrapped(entry.Name)));
        if(fits.Status.Length>0)queueRows.Add(new("refit-status","Status",()=>ImGui.TextWrapped(fits.Status)));
        groups.Add(new("queue","Refit queue",new Topic("Queue",queueRows.ToArray())));
        if(editBook!=null)groups.Add(new("advanced","Advanced refit settings",new Topic("Priority",new Setting("priority","Minimum generated refit priority",()=>{int priority=editBook.RefitPriority;if(ImGui.InputInt("##priority",ref priority))editBook.RefitPriority=priority;}))));
        if(bodyMigrationNotes.Length>0)groups.Add(new("migration","Migrated choices",new Topic("Changes",bodyMigrationNotes.Select((note,index)=>new Setting("note-"+index,"Change "+(index+1),()=>ImGui.TextWrapped(note))).ToArray())));
        installationPage.Draw("installation-settings",groups,false);
    }
    private void DrawIntegrations()
    {
        if(!Ready())return;
        var groups=new List<AetherglassUI.Group>();
        foreach(string id in IntegrationIds.All)
        {
            var choice=Editing.Integration(id);var mod=LinkedMod(id,choice);
            var candidates=integrationMods.Where(m=>m.Family==id).ToArray();
            string current=integrationLinks.GetValueOrDefault(id)??mod?.Directory??candidates.FirstOrDefault()?.Directory??"";
            var options=candidates.Select(m=>new ChoiceOption(m.Directory,m.Name+" ("+m.Directory+")")).Concat(installedIntegrationChoices.Where(p=>!candidates.Any(m=>m.Directory==p.Key)).OrderBy(p=>p.Value).Select(p=>new ChoiceOption(p.Key,p.Value+" ("+p.Key+")"))).ToArray();
            var rows=new List<Setting>
            {
                new("managed","Managed by Aetherform",()=>{bool managed=choice.Managed;if(ImGui.Checkbox("##managed",ref managed))choice.Managed=managed;},Detail:"Set enabled state and appearance on Body detail."),
                new("linked","Linked mod",()=>ImGui.TextWrapped(mod?.Name??"No unique linked mod")),
                new("installed","Installed mod",()=>
                {
                    if(options.Length==0){ImGui.TextWrapped("Install the compatible mod in Penumbra first.");return;}
                    current=ChoiceControls.Select("##installed",current,options,"Choose installed mod");integrationLinks[id]=current;
                }),
                new("link","Mod identity",()=>{if(Controls.ActionButton("Link installed mod"))LinkIntegration(id,current);}){DisabledReason=()=>current.Length==0?"Choose an installed mod.":null}
            };
            if(!choice.Managed)rows.Add(new("restore","Release management",()=>ImGui.TextWrapped("Apply to restore the settings saved before Aetherform took over.")));
            groups.Add(new(id,IntegrationIds.Name(id),new Topic("Management",rows.ToArray())));
        }
        integrationsPage.Draw("integration-settings",groups,false);
    }
}
