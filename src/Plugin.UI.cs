using System.Numerics;
using AetherglassUI;
using Dalamud.Bindings.ImGui;

namespace Aetherform;

public sealed partial class Plugin
{
    private readonly WindowShell shell = new();
    private bool visible;
    private string presetName = "";

    private void Draw()
    {
        if (!visible) return;
        ImGui.SetNextWindowSize(new Vector2(640, 700), ImGuiCond.FirstUseEver);
        WindowShell.PushHostStyle();
        try
        {
            bool open = ImGui.Begin("Aetherform###AetherformMain", ref visible, WindowShell.HostFlags);
            try
            {
                if (open) shell.Draw("Aetherform", "", [
                    new Destination("body", "Body and setup", "", DrawBody) { DrawIcon = DrawBodyIcon },
                    new Destination("hair", "Body hair", "", DrawBodyHair) { DrawIcon = DrawBodyIcon },
                    new Destination("physics", "Physics preset builder", "", DrawPhysics) { DrawIcon = DrawPhysicsIcon }
                ], DrawHeaderMark);
            }
            finally { ImGui.End(); }
        }
        catch (Exception ex) { Report(ex); }
        finally { WindowShell.PopHostStyle(); }
    }

    private void DrawHeaderMark(Vector2 position, float size)
    {
        var texture = textures.GetFromManifestResource(typeof(Plugin).Assembly, "Aetherform.mark.png").GetWrapOrDefault();
        if (texture != null)
            ImGui.GetWindowDrawList().AddImage(texture.Handle, position, position + new Vector2(size),
                new Vector2(.10f), new Vector2(.90f));
    }

    private static void DrawBodyIcon(Vector2 position, float size, uint color)
    {
        var draw = ImGui.GetWindowDrawList();
        Vector2 Point(float x, float y) => position + size * new Vector2(x, y);
        draw.AddCircleFilled(Point(.5f, .24f), size * .2f, color);
        draw.AddRectFilled(Point(.08f, .5f), Point(.92f, .93f), color, size * .18f);
    }

    private static void DrawPhysicsIcon(Vector2 position, float size, uint color)
    {
        var draw = ImGui.GetWindowDrawList();
        float[] stops = [.35f, .72f, .45f];
        for (int row = 0; row < stops.Length; row++)
        {
            var start = position + size * new Vector2(.05f, .17f + row * .33f);
            draw.AddLine(start, start + new Vector2(.90f * size, 0), color, size * .09f);
            draw.AddCircleFilled(start + new Vector2(stops[row] * size, 0), size * .12f, color);
        }
    }

    private bool Collection()
    {
        if (bank == null)
        {
            ImGui.TextWrapped(status.Length == 0 ? "Loading Aetherform..." : status);
            return false;
        }
        if (collections.Count == 0)
        {
            ImGui.TextWrapped("Load Penumbra to select a collection.");
            return false;
        }
        Controls.Row("target", "Penumbra collection", "", () =>
        {
            if (!ImGui.BeginCombo("##collection", collections.GetValueOrDefault(selected) ?? "Choose collection")) return;
            try
            {
                foreach (var (id, name) in collections.OrderBy(p => p.Value))
                    if (id != Guid.Empty && ImGui.Selectable(name + "###" + id, selected == id)) Select(id);
            }
            finally { ImGui.EndCombo(); }
        });
        return selected != Guid.Empty && collections.ContainsKey(selected);
    }

    private void DrawBody()
    {
        if (!Collection()) return;
        DrawBodyControls(0);
        Controls.Row("refit", "Refit gear on equip", "Fits vanilla and YAB/Rue gear to this collection's Smallclothes body.", () =>
        {
            bool enabled = !profiles.RefitDisabled.Contains(selected);
            if (Controls.Switch("enabled", enabled) == enabled) return;
            if (enabled) profiles.RefitDisabled.Add(selected);
            else profiles.RefitDisabled.Remove(selected);
            Save();
            nextPoll = 0;
        });
        int priority=profiles.RefitPriority;
        if(ImGui.InputInt("Minimum generated refit priority",ref priority))
        {
            profiles.RefitPriority=priority;
            Save();
            nextPoll=0;
        }
        if (fits.Status.Length > 0) ImGui.TextWrapped(fits.Status);
        var queue = fits.Queue;
        ImGui.Separator();
        ImGui.TextUnformatted(queue.Active == null ? "No refit processing" : "Processing: " + queue.Active.Name);
        if (queue.Detail.Length > 0) ImGui.TextWrapped(queue.Detail);
        ImGui.TextUnformatted($"Queued refits: {queue.Waiting.Length}");
        if (queue.Waiting.Length > 0 && ImGui.BeginChild("refitQueue", new Vector2(0, 140), true))
        {
            foreach (var entry in queue.Waiting) ImGui.TextWrapped(entry.Name);
            ImGui.EndChild();
        }
        else if (queue.Waiting.Length > 0) ImGui.EndChild();
        ImGui.Separator();
        ImGui.TextWrapped("Body files update automatically when an older version is found. Edit choices here and apply them to the selected collection.");
        if(bodyReleaseCheck!=null) ImGui.TextUnformatted("Checking for body updates...");
        if (bodyNeedsUpdate)
            ImGui.TextWrapped($"Installed body: {installedBodyVersion ?? "unknown"}. Update the existing mod to body {bodyRelease.Version} with required body-part choices.");
        ImGui.BeginDisabled(installing != null || download != null || bodyUpdate != null || bodyReleaseCheck!=null);
        try
        {
            if (Controls.ActionButton(bodyNeedsUpdate ? "Update installed body" : body == null ? "Install body" : "Enable installed body")) Install();
        }
        finally { ImGui.EndDisabled(); }
        if (status.Length > 0) ImGui.TextWrapped(status);
    }

    private void DrawBodyHair()
    {
        if (!Collection()) return;
        DrawBodyControls(1);
        if(status.Length>0) ImGui.TextWrapped(status);
    }

    private void DrawBodyControls(int page)
    {
        if(bodyCatalog==null || bodyDraft==null) { ImGui.TextWrapped("Install the body to configure it here.");return; }
        if(bodyDraftCollection!=selected) { ImGui.TextWrapped("Loading collection choices...");return; }
        ImGui.BeginDisabled(download!=null || bodyUpdate!=null || installing!=null);
        try
        {
            foreach(var group in bodyCatalog.Groups.Where(g=>g.Page==page))
            {
                Controls.Row("body-"+group.Name,group.Name,"",()=>
                {
                    var choices=bodyDraft[group.Name];
                    if(group.Multiple)
                    {
                        foreach(string option in group.Options)
                        {
                            bool enabled=choices.Contains(option);
                            if(ImGui.Checkbox(option+"##"+group.Name,ref enabled))
                            {if(enabled)choices.Add(option);else choices.Remove(option);}
                        }
                    }
                    else if(group.Options.Length==1) ImGui.TextUnformatted(group.Options[0]);
                    else
                    {
                        string value=Controls.Choice("##body-choice",choices.FirstOrDefault()??group.Defaults[0],group.Options);
                        bodyDraft[group.Name]=[value];
                    }
                });
            }
            if(Controls.ActionButton("Apply body settings")) ApplyBodyChoices();
            ImGui.SameLine();
            if(Controls.ActionButton("Load current mod settings"))
                LoadBodyChoices(pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc(),true);
        }
        finally { ImGui.EndDisabled(); }
        if(bodyMigrationNotes.Length>0 && ImGui.CollapsingHeader("Migrated choices"))
            foreach(string note in bodyMigrationNotes) ImGui.TextWrapped(note);
        ImGui.Separator();
    }

    private void DrawPhysics()
    {
        if (!Collection() || bank == null) return;
        for (int i = 0; i < bank.Index.Areas.Length; i++)
        {
            var area = bank.Index.Areas[i];
            if (i == 0 && bank.HasMotion)
            {
                var style = bank.ChestStyles.Single(s => s.Indices.Contains(draft[0]));
                Controls.Row(area.Name, area.Name, "", () =>
                {
                    var name = Controls.Choice("##style", style.Name, bank.ChestStyles.Select(s => s.Name).ToArray());
                    if (name == style.Name) return;
                    style = bank.ChestStyles.Single(s => s.Name == name);
                    int standard = Array.IndexOf(style.Variations, "Standard");
                    draft[0] = style.Indices[Math.Max(0, standard)];
                });
                if (style.Indices.Length > 1)
                    Controls.Row("chestVariation", "Chest variation", "", () =>
                    {
                        int j = Array.IndexOf(style.Indices, draft[0]);
                        var value = Controls.Choice("##variation", style.Variations[j], style.Variations);
                        draft[0] = style.Indices[Array.IndexOf(style.Variations, value)];
                    });
                continue;
            }
            Controls.Row(area.Name, area.Name, "", () =>
            {
                var value = Controls.Choice("##choice", area.Values[draft[i]], area.Values);
                draft[i] = Array.IndexOf(area.Values, value);
            });
        }
        if (Controls.ActionButton("Apply to collection")) Apply();
        ImGui.SameLine();
        if (Controls.ActionButton("Load body defaults")) draft = bank.Defaults;
        if (status.Length > 0) ImGui.TextWrapped(status);
        Controls.Row("name", "Preset name", "", () => Controls.Text(ref presetName, 64));
        if (Controls.ActionButton("Save named preset") && !string.IsNullOrWhiteSpace(presetName))
        {
            profiles.Named[presetName.Trim()] = [..draft];
            Save();
            status = "Saved " + presetName.Trim() + ".";
        }
        if (profiles.Named.Count > 0)
            Controls.Row("saved", "Load a saved preset", "", () =>
            {
                if (!ImGui.BeginCombo("##saved", "Choose preset")) return;
                try
                {
                    foreach (var (name, picks) in profiles.Named.OrderBy(p => p.Key))
                        if (bank.Valid(picks) && ImGui.Selectable(name))
                        {
                            draft = [..picks];
                            presetName = name;
                        }
                }
                finally { ImGui.EndCombo(); }
            });
    }
}
