using System.Numerics;
using AetherglassUI;
using Dalamud.Bindings.ImGui;

namespace Aetherform;

public sealed partial class Plugin
{
    private string selectedOverlay="";
    private static void DrawOverlayIcon(Vector2 position,float size,uint color)
    {
        var draw=ImGui.GetWindowDrawList();Vector2 P(float x,float y)=>position+size*new Vector2(x,y);float thickness=Math.Max(1,size*.07f);
        draw.AddQuad(P(.5f,.05f),P(.95f,.3f),P(.5f,.55f),P(.05f,.3f),color,thickness);
        foreach(float y in new[]{.5f,.72f}){draw.AddLine(P(.05f,y),P(.5f,y+.25f),color,thickness);draw.AddLine(P(.5f,y+.25f),P(.95f,y),color,thickness);}
    }
    private void DrawOverlays()
    {
        if(!Ready())return;
        if(appearance==null){ImGui.TextWrapped(appearanceStatus);return;}
        var catalogue=appearance.Manifest.Overlays;var rows=OverlayList.Rows(Editing);
        if(Controls.ActionButton("Add overlay"))ImGui.OpenPopup("add-overlay");
        if(ImGui.BeginPopup("add-overlay"))
        {
            foreach(var definition in catalogue.Where(d=>!rows.Contains(d.Id)))
                if(ImGui.Selectable(definition.Name))
                {
                    OverlayList.Add(Editing);OverlayList.Select(Editing,OverlayList.Rows(Editing).Last(),definition);
                    selectedOverlay=definition.Id;
                }
            if(catalogue.All(d=>rows.Contains(d.Id)))ImGui.TextDisabled("All available overlays have been added.");
            ImGui.EndPopup();
        }
        rows=OverlayList.Rows(Editing);
        if(rows.Length==0){ImGui.TextWrapped("Add an overlay to choose its design and colours.");return;}
        if(!rows.Contains(selectedOverlay))selectedOverlay=rows[0];
        float scale=ImGui.GetTextLineHeight()/16f;
        if(ImGui.BeginListBox("##overlays",new Vector2(-1,Math.Min(rows.Length,5)*ImGui.GetFrameHeightWithSpacing()+8*scale)))
        {
            foreach(string id in rows)
            {
                string name=catalogue.FirstOrDefault(d=>d.Id==id)?.Name??"Select overlay…";
                if(ImGui.Selectable(name+"##"+id,selectedOverlay==id))selectedOverlay=id;
            }
            ImGui.EndListBox();
        }
        int index=Array.IndexOf(rows,selectedOverlay);
        ImGui.BeginDisabled(index<=0);if(Controls.ActionButton("Move up"))OverlayList.Move(Editing,selectedOverlay,-1);ImGui.EndDisabled();
        ImGui.SameLine();ImGui.BeginDisabled(index>=rows.Length-1);if(Controls.ActionButton("Move down"))OverlayList.Move(Editing,selectedOverlay,1);ImGui.EndDisabled();
        ImGui.SameLine();if(Controls.ActionButton("Remove")){OverlayList.Remove(Editing,selectedOverlay);return;}
        ImGui.Spacing();
        string row=selectedOverlay;var selected=catalogue.FirstOrDefault(d=>d.Id==row);
        Controls.Row("overlay-design","Design","",()=>
        {
            var available=catalogue.Where(d=>d.Id==row||!rows.Contains(d.Id)).Select(d=>new ChoiceOption(d.Id,d.Name)).ToArray();
            string value=ChoiceControls.Select("##design",selected?.Id??"",available);
            if(value.Length>0&&value!=row){OverlayList.Select(Editing,row,catalogue.Single(d=>d.Id==value));selectedOverlay=value;}
        });
        if(selected!=null&&Editing.Overlays.TryGetValue(row,out var choice))
        {
            Controls.Row("overlay-preset","Colour preset","",()=>choice.Color=ChoiceControls.Select("##preset",choice.Color,selected.ColorChoices.Select(c=>new ChoiceOption(c,c)).ToArray()));
            if(choice.Color=="Custom")for(int i=0;i<selected.ColorChannels.Length;i++)
            {
                int channel=i;Controls.Row("overlay-ink-"+i,selected.ColorChannels[i],"",()=>
                {
                    var color=Color(selected.CustomColor(choice,channel));
                    if(ImGui.ColorEdit3("##ink",ref color))selected.SetCustomColor(choice,channel,Hex(color));
                },FieldLayout.Color);
            }
        }
        if(!string.IsNullOrEmpty(appearanceStatus))ImGui.TextWrapped(appearanceStatus);
    }
}
