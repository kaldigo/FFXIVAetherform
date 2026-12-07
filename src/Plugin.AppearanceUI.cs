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
        var overlays = new List<Setting>();
        foreach (var definition in appearance.Manifest.Overlays)
        {
            if (!Editing.Overlays.TryGetValue(definition.Id,out var choice)) choice = new() { Color=definition.ColorChoices.First() };
            var selection = choice;
            overlays.Add(new("overlay-" + definition.Id,definition.Name,() => {
                bool value = selection.Enabled; if (ImGui.Checkbox("##enabled",ref value)) { selection.Enabled=value;Editing.Overlays[definition.Id]=selection; }
            }));
            if (!choice.Enabled) continue;
            overlays.Add(new("overlay-color-" + definition.Id,"Colour",() => {
                selection.Color = ChoiceControls.Select("##preset",selection.Color,definition.ColorChoices.Select(c => new ChoiceOption(c,c)).ToArray());
            }));
            if (choice.Color == "Custom" && definition.Method == OverlayMethod.Shader)
                overlays.Add(new("overlay-custom-" + definition.Id,"Custom colour",() => {
                    var value = Color(selection.Custom); if (ImGui.ColorEdit3("##custom",ref value)) selection.Custom=Hex(value);
                }));
        }
        if (overlays.Count > 0) groups.Add(new("overlays","Marks & tattoos",new Topic("Overlays",overlays.ToArray())));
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
