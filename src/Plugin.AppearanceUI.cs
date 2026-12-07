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
        void Scope(string id, string label, Func<AppearanceScope> get, Action<AppearanceScope> set, List<Setting> rows) => rows.Add(new(id,label,() => {
            string value = ChoiceControls.Select("##scope",get().ToString(),Enum.GetValues<AppearanceScope>().Select(s => new ChoiceOption(s.ToString(),s.ToString())).ToArray());
            set(Enum.Parse<AppearanceScope>(value));
        }));
        var tails = new List<Setting>(); Scope("better-tails","Better Miqo’te tails",() => options.Tails,value => options.Tails=value,tails);
        groups.Add(new("better-tails","Tails",new Topic("Applies to",tails.ToArray())));
        var ears = new List<Setting>(); Scope("ear-scope","Replacement ears",() => options.Ears,value => { options.Ears=value;options.ReplacementEars=true; },ears);
        if (options.Ears != AppearanceScope.Off)
        {
            ears.Add(new("ear-highlights","Ear tips",() => {
                string value=ChoiceControls.Select("##tips",(Editing.HighlightTips??options.HighlightTips)?"Highlights":"Off",[new("Off","Off"),new("Highlights","Highlights")]); Editing.HighlightTips=value=="Highlights";
            }));
        }
        groups.Add(new("ear-appearance","Ears",new Topic("Appearance",ears.ToArray())));
        if (appearanceStatus.Length > 0) groups.Add(new("appearance-status","Appearance",new Topic("Status",new Setting("generation-status","Resources",() => ImGui.TextWrapped(appearanceStatus)))));
    }
}
