using AetherglassUI;
using Dalamud.Bindings.ImGui;

namespace Aetherform;

public sealed partial class Plugin
{
    private void AppearanceGroups(List<Group> groups)
    {
        if (appearance == null)
        {
            if(!string.IsNullOrEmpty(appearanceStatus))groups.Add(new("appearance-loading","Appearance",new Topic("Options",new Setting("appearance-loading-status","Status",()=>ImGui.TextWrapped(appearanceStatus)))));
            return;
        }
        var options = editBook!.Miqote;
        void Targets(string id, string label,Func<List<Guid>?> get,Action<List<Guid>> set,List<Setting> rows)=>rows.Add(new(id,label,()=>{
            var selected=get()??[];
            string Name(Guid key)=>collections.GetValueOrDefault(key)??"Unavailable collection ("+key.ToString()[..8]+")";
            string summary=selected.Count==0?"Off":string.Join(", ",selected.Select(Name));
            if(!ImGui.BeginCombo("##collections",summary))return;
            try
            {
                if(ImGui.Selectable("Off",selected.Count==0,ImGuiSelectableFlags.DontClosePopups)){selected=[];set(selected);}
                foreach(var key in collections.Where(p=>p.Key!=Guid.Empty).OrderBy(p=>p.Value,StringComparer.OrdinalIgnoreCase).ThenBy(p=>p.Key).Select(p=>p.Key).Concat(selected.Where(key=>!collections.ContainsKey(key))).ToArray())
                    if(ImGui.Selectable(Name(key)+"##"+key,selected.Contains(key),ImGuiSelectableFlags.DontClosePopups))
                    {selected=selected.Contains(key)?selected.Where(id=>id!=key).ToList():selected.Append(key).Order().ToList();set(selected);}
            }
            finally{ImGui.EndCombo();}
        }));
        var tails = new List<Setting>(); Targets("better-tails","Collections",()=>options.TailCollections,value=>options.TailCollections=value,tails);
        groups.Add(new("better-tails","Tails",new Topic("Applies to",tails.ToArray())));
        var ears = new List<Setting>(); Targets("ear-scope","Collections",()=>options.EarCollections,value=>{options.EarCollections=value;options.ReplacementEars=true;},ears);
        if (options.EarCollections is {Count:>0})
        {
            ears.Add(new("ear-highlights","Ear tips",() => {
                string value=ChoiceControls.Select("##tips",(Editing.HighlightTips??options.HighlightTips)?"Highlights":"Off",[new("Off","Off"),new("Highlights","Highlights")]); Editing.HighlightTips=value=="Highlights";
            }));
        }
        groups.Add(new("ear-appearance","Ears",new Topic("Appearance",ears.ToArray())));
        if (appearanceStatus.Length > 0) groups.Add(new("appearance-status","Appearance",new Topic("Status",new Setting("generation-status","Resources",() => ImGui.TextWrapped(appearanceStatus)))));
    }
}
