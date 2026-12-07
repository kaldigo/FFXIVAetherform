using System.Numerics;
using AetherglassUI;
using Dalamud.Bindings.ImGui;

namespace Aetherform;

public sealed partial class Plugin
{
    private string overlaySearch="";
    private bool overlayPickerRequested;
    private void OpenOverlayPicker(){overlaySearch="";overlayPickerRequested=true;}
    private static Vector3 OverlayBackdrop(Vector2 uv)
    {
        var viewport=ImGui.GetMainViewport();var point=ImGui.GetWindowPos()+uv*ImGui.GetWindowSize();
        return WorkspacePanels.BackdropColor(Vector2.Clamp((point-viewport.WorkPos)/viewport.WorkSize,Vector2.Zero,Vector2.One));
    }
    private static void DrawOverlayIcon(Vector2 position,float size,uint color)
    {
        var draw=ImGui.GetWindowDrawList();Vector2 P(float x,float y)=>position+size*new Vector2(x,y);float thickness=Math.Max(1,size*.07f);
        draw.AddQuad(P(.5f,.05f),P(.95f,.3f),P(.5f,.55f),P(.05f,.3f),color,thickness);
        foreach(float y in new[]{.5f,.72f}){draw.AddLine(P(.05f,y),P(.5f,y+.25f),color,thickness);draw.AddLine(P(.5f,y+.25f),P(.95f,y),color,thickness);}
    }
    private static bool OverlayAction(string id,int action,string hint)
    {
        float s=WorkspaceControls.Scale;bool clicked=ImGui.Button("###"+id,new Vector2(26*s));
        var draw=ImGui.GetWindowDrawList();var centre=(ImGui.GetItemRectMin()+ImGui.GetItemRectMax())/2;
        uint ink=ImGui.GetColorU32(ImGuiCol.Text);
        void L(float x,float y,float a,float b)=>draw.AddLine(centre+new Vector2(x,y)*s,centre+new Vector2(a,b)*s,ink,1.3f*s);
        if(action==0){L(0,8,0,-8);L(-5,-3,0,-8);L(0,-8,5,-3);}
        else if(action==1){L(0,-8,0,8);L(-5,3,0,8);L(0,8,5,3);}
        else{L(-8,-5,8,-5);L(-3,-5,-3,-8);L(-3,-8,3,-8);L(3,-8,3,-5);L(-6,-5,-5,8);L(-5,8,5,8);L(5,8,6,-5);L(-2,-2,-2,5);L(2,-2,2,5);}
        if(ImGui.IsItemHovered())ImGui.SetTooltip(hint);return clicked;
    }
    private void DrawOverlays()
    {
        if(!Ready())return;
        if(appearance==null){ImGui.TextWrapped(appearanceStatus);return;}
        WorkspacePanels.PushStyle();
        try{DrawOverlayCards();}
        finally{WorkspacePanels.PopStyle();}
    }
    private void DrawOverlayCards()
    {
        var catalogue=appearance!.Manifest.Overlays;var rows=OverlayList.Rows(Editing);float s=WorkspaceControls.Scale;
        if(WorkspacePanels.PrimaryButton("+ Add overlay",new Vector2(136*s,30*s)))OpenOverlayPicker();
        if(overlayPickerRequested){ImGui.OpenPopup("overlay-picker");overlayPickerRequested=false;}
        if(WorkspaceControls.BeginPicker("overlay-picker",320,340))
        {
            try
            {
                WorkspaceControls.PickerHeading("Add overlay");ImGui.SetNextItemWidth(-1);
                ImGui.InputTextWithHint("##search","Search designs or artist",ref overlaySearch,120);ImGui.Spacing();
                bool visible=ImGui.BeginChild("overlay-results",new Vector2(0,250*s));
                try
                {
                    if(visible)
                    {
                        var available=catalogue.Where(d=>!rows.Contains(d.Id)&&(string.IsNullOrWhiteSpace(overlaySearch)||(d.Name+" "+d.Author).Contains(overlaySearch.Trim(),StringComparison.OrdinalIgnoreCase))).ToArray();
                        foreach(var definition in available)
                        {
                            ImGui.PushID(definition.Id);
                            if(ImGui.Selectable(definition.Name)){OverlayList.Add(Editing);OverlayList.Select(Editing,OverlayList.Rows(Editing).Last(),definition);ImGui.CloseCurrentPopup();}
                            if(ImGui.IsItemHovered()&&definition.Author.Length>0)ImGui.SetTooltip("Artwork: "+definition.Author);
                            ImGui.PopID();
                        }
                        if(available.Length==0)ImGui.TextDisabled("No matching overlays to add.");
                    }
                }
                finally{ImGui.EndChild();}
            }
            finally{WorkspaceControls.EndPicker();}
        }
        rows=OverlayList.Rows(Editing);ImGui.Spacing();
        if(rows.Length==0)ImGui.TextWrapped("Add an overlay to choose its design and colours.");
        for(int index=0;index<rows.Length;index++)
        {
            string row=rows[index];var definition=catalogue.FirstOrDefault(d=>d.Id==row);int position=index;
            WorkspacePanels.Section("overlay-"+row,$"{index+1} · "+(definition?.Name??"Select overlay"),()=>
            {
                WorkspacePanels.Row("design","Design",()=>
                {
                    var choices=catalogue.Where(d=>d.Id==row||!rows.Contains(d.Id)).Select(d=>new ChoiceOption(d.Id,d.Name)).ToArray();
                    string next=ChoiceControls.Select("##design",definition?.Id??"",choices);
                    if(next.Length>0&&next!=row)OverlayList.Select(Editing,row,catalogue.Single(d=>d.Id==next));
                },height:32);
                WorkspacePanels.Row("layer","Layer",()=>
                {
                    ImGui.BeginDisabled(position==0);if(OverlayAction("up",0,"Move layer up"))OverlayList.Move(Editing,row,-1);ImGui.EndDisabled();
                    ImGui.SameLine(0,5*s);ImGui.BeginDisabled(position==rows.Length-1);if(OverlayAction("down",1,"Move layer down"))OverlayList.Move(Editing,row,1);ImGui.EndDisabled();
                    ImGui.SameLine(0,5*s);if(OverlayAction("remove",2,"Remove overlay; retain saved colours"))OverlayList.Remove(Editing,row);
                },height:34);
                if(definition==null||!Editing.Overlays.TryGetValue(row,out var choice))return;
                WorkspacePanels.Row("preset","Colour preset",()=>choice.Color=ChoiceControls.Select("##preset",choice.Color,definition.ColorChoices.Select(c=>new ChoiceOption(c,c)).ToArray()),height:32);
                if(choice.Color=="Custom")for(int i=0;i<definition.ColorChannels.Length;i++)
                {
                    int channel=i;WorkspacePanels.Row("ink-"+i,definition.ColorChannels[i],()=>
                    {
                        var rgb=Color(definition.CustomColor(choice,channel));uint packed=ImGui.ColorConvertFloat4ToU32(new Vector4(rgb,1));
                        if(WorkspaceControls.Swatch("##ink",packed,definition.ColorChannels[channel],ImGui.IsPopupOpen("ink-picker"),34))ImGui.OpenPopup("ink-picker");
                        if(WorkspaceControls.BeginPicker("ink-picker",288,330))
                        {
                            try{WorkspaceControls.PickerHeading(definition.ColorChannels[channel]);if(ImGui.ColorPicker3("##colour",ref rgb,ImGuiColorEditFlags.DisplayHex|ImGuiColorEditFlags.NoSidePreview))definition.SetCustomColor(choice,channel,Hex(rgb));}
                            finally{WorkspaceControls.EndPicker();}
                        }
                    },height:40);
                }
                if(definition.Author.Length>0)ImGui.TextDisabled("Artwork: "+definition.Author);
            },8,10);
        }
        if(!string.IsNullOrEmpty(appearanceStatus))WorkspacePanels.Note(appearanceStatus);
    }
}
