using AetherglassUI;
using Dalamud.Bindings.ImGui;

namespace Aetherform;

public sealed partial class Plugin
{
    private readonly SettingsPage overlaysPage=new();
    private void DrawOverlays()
    {
        if(!Ready())return;
        if(appearance==null){ImGui.TextWrapped(appearanceStatus);return;}
        var catalogue=appearance.Manifest.Overlays;
        if(Controls.ActionButton("Add overlay"))OverlayList.Add(Editing);
        var rows=OverlayList.Rows(Editing);var groups=new List<Group>();
        if(rows.Length==0)ImGui.TextWrapped("Add an overlay, then choose its design and colours.");
        foreach(string row in rows)
        {
            var definition=catalogue.FirstOrDefault(d=>d.Id==row);var fields=new List<Setting>();
            fields.Add(new("design-"+row,"Overlay",()=>
            {
                var available=new[]{new ChoiceOption("","Select overlay…")}.Concat(catalogue.Where(d=>d.Id==row||!rows.Contains(d.Id)).Select(d=>new ChoiceOption(d.Id,d.Name))).ToArray();
                string selected=ChoiceControls.Select("##design",definition?.Id??"",available);
                if(selected.Length>0&&selected!=row)OverlayList.Select(Editing,row,catalogue.Single(d=>d.Id==selected));
            }));
            if(definition!=null&&Editing.Overlays.TryGetValue(row,out var choice))
            {
                fields.Add(new("enabled-"+row,"Enabled",()=>{bool enabled=choice.Enabled;if(ImGui.Checkbox("##enabled",ref enabled))choice.Enabled=enabled;}));
                fields.Add(new("preset-"+row,"Colour preset",()=>choice.Color=ChoiceControls.Select("##preset",choice.Color,definition.ColorChoices.Select(c=>new ChoiceOption(c,c)).ToArray())));
                if(choice.Color=="Custom")for(int i=0;i<definition.ColorChannels.Length;i++)
                {
                    int channel=i;fields.Add(new("ink-"+row+"-"+i,definition.ColorChannels[i],()=>
                    {
                        var color=Color(definition.CustomColor(choice,channel));
                        if(ImGui.ColorEdit3("##ink",ref color))definition.SetCustomColor(choice,channel,Hex(color));
                    }));
                }
            }
            fields.Add(new("actions-"+row,"Layer",()=>
            {
                if(Controls.ActionButton("Move up"))OverlayList.Move(Editing,row,-1);
                ImGui.SameLine();if(Controls.ActionButton("Move down"))OverlayList.Move(Editing,row,1);
                ImGui.SameLine();if(Controls.ActionButton("Remove"))OverlayList.Remove(Editing,row);
            }));
            groups.Add(new("layer-"+row,"Overlay "+(Array.IndexOf(rows,row)+1),new Topic("Appearance",fields.ToArray())));
        }
        if(!string.IsNullOrEmpty(appearanceStatus))ImGui.TextWrapped(appearanceStatus);
        overlaysPage.Draw("overlay-list",groups,false);
    }
}
