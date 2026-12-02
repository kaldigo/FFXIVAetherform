using System.Text.Json;
using Dalamud.Game.Command;
using Dalamud.Plugin;
using Dalamud.Plugin.Services;

namespace Aetherform;

internal sealed class Profiles
{
    public Dictionary<Guid, int[]> Applied { get; set; } = [];
    public int RefitPriority { get; set; } = -1;
    public HashSet<Guid> RefitDisabled { get; set; } = [];
    public Dictionary<string, int[]> Named { get; set; } = [];
}

public sealed partial class Plugin : IDalamudPlugin
{
    private const string Tag = "Aetherform physics preset";
    private readonly IDalamudPluginInterface pi;
    private readonly IFramework framework;
    private readonly ICommandManager commands;
    private readonly IPluginLog log;
    private readonly ITextureProvider textures;
    private readonly EquipRefits fits;
    private readonly string settings;
    private PhysicsBank? bank;
    private readonly string payloadDirectory, cacheDirectory;
    private readonly Profiles profiles;
    private readonly Dictionary<Guid, (string Key, int Priority)> active = [];
    private Dictionary<Guid, string> collections = [];
    private string? body;
    private string? installedBodyVersion;
    private bool bodyNeedsUpdate;
    private sealed record BodySettings(bool Enabled, int Priority, Dictionary<string, List<string>> Options);
    private Dictionary<Guid, BodySettings>? bodyUpdateSettings;
    private readonly Dictionary<string, (DateTime LastWrite, string? Version)> versions = [];
    private Guid selected;
    private Guid? installing;
    private readonly CancellationTokenSource downloadLifetime = new();
    private Task<string>? download;
    private Task<BodyModUpdate>? bodyUpdate;
    private string? updatingBody;
    private Guid downloadCollection;
    private long deadline, nextPoll;
    private string status = "";
    private int[] draft;

    public Plugin(IDalamudPluginInterface pi, IFramework framework, ICommandManager commands, IPluginLog log, ITextureProvider textures, IDataManager data, IObjectTable objects)
    {
        this.pi = pi;
        this.framework = framework;
        this.commands = commands;
        this.log = log;
        this.textures = textures;
        var folder = pi.AssemblyLocation.DirectoryName!;
        
        var config = pi.GetPluginConfigDirectory();
        Directory.CreateDirectory(config);
        settings = Path.Combine(config, "profiles.json");
        profiles = File.Exists(settings) ? JsonSerializer.Deserialize<Profiles>(File.ReadAllText(settings))! : new();
        payloadDirectory = File.Exists(Path.Combine(folder, "physics.zip")) ? folder : Path.Combine(config, "payload");
        cacheDirectory = Path.Combine(config, "physics");
        fits = new(pi, data, objects, log, config);
        draft = [];
        shell.Close = () => visible = false;
        commands.AddHandler("/aetherform", new CommandInfo((_, _) => Open()) { HelpMessage = "Open the Aetherform installer and physics builder." });
        pi.UiBuilder.Draw += Draw;
        pi.UiBuilder.OpenMainUi += Open;
        pi.UiBuilder.OpenConfigUi += Open;
        pi.GetIpcSubscriber<object>("Penumbra.Initialized").Subscribe(Reset);
        framework.Update += Tick;
    }

    private void Open() { visible = true; nextPoll = 0; }
    private void Reset() { active.Clear(); fits.Reset(); nextPoll = 0; }
    private void Save()
    {
        File.WriteAllText(settings + ".tmp", JsonSerializer.Serialize(profiles));
        File.Move(settings + ".tmp", settings, true);
    }
    private void Select(Guid id)
    {
        selected = id;
        draft = profiles.Applied.TryGetValue(id, out var picks) && bank?.Valid(picks) == true ? [.. picks] : bank?.Defaults ?? [];
    }
    private void Tick(IFramework _)
    {

        if (Environment.TickCount64 < nextPoll) return;
        nextPoll = Environment.TickCount64 + 2000;
        try
        {
            if (bank == null)
            {
                bank = new(payloadDirectory, cacheDirectory);
                Select(selected);
            }
            var mods = pi.GetIpcSubscriber<Dictionary<string, string>>("Penumbra.GetModList");
            if (!mods.HasFunction) { collections.Clear(); active.Clear(); fits.Reset(); body = null; installedBodyVersion = null; bodyNeedsUpdate = false; return; }
            collections = pi.GetIpcSubscriber<Dictionary<Guid, string>>("Penumbra.GetCollections.V5").InvokeFunc();
            if (!collections.ContainsKey(selected))
            {
                var player = pi.GetIpcSubscriber<int,(bool,bool,(Guid,string))>("Penumbra.GetCollectionForObject.V5").InvokeFunc(0);
                Select(player.Item1 ? player.Item3.Item1 : Guid.Empty);
            }
            var root = pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc();
            bool EnabledBody(string directory)
            {
                var result = pi.GetIpcSubscriber<Guid,string,string,bool,bool,int,
                    (int,(bool,int,Dictionary<string,List<string>>,bool,bool)?)>("Penumbra.GetCurrentModSettingsWithTemp")
                    .InvokeFunc(selected,directory,"",true,false,0);
                return result.Item1 == 0 && result.Item2 is { Item1: true };
            }
            var bodies = mods.InvokeFunc().Where(m => m.Value == "Aetherform")
                .Select(m => (Directory: m.Key, Version: BodyVersion(Path.Combine(root, m.Key, "meta.json"))))
                .OrderByDescending(m => EnabledBody(m.Directory))
                .ThenByDescending(m => BodySetup.IsCurrentVersion(m.Version))
                .ThenByDescending(m => Version.TryParse(m.Version, out var value) ? value : new Version(0, 0))
                .ToArray();
            body = bodies.FirstOrDefault().Directory;
            installedBodyVersion = bodies.FirstOrDefault().Version;
            bodyNeedsUpdate = body != null && (!BodySetup.IsCurrentVersion(installedBodyVersion) ||
                installedBodyVersion == BodySetup.Version && !BodySetup.RequiredSlots(System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllBytes(Path.Combine(root,body,"meta.json")))!.AsObject()));
            if (bodyUpdate != null)
            {
                if (!bodyUpdate.IsCompleted) return;
                var completed = bodyUpdate; bodyUpdate = null;
                using var update = completed.GetAwaiter().GetResult();
                body = updatingBody!; updatingBody = null;
                update.Complete(() => Check(pi.GetIpcSubscriber<string,string,int>("Penumbra.ReloadMod.V5").InvokeFunc(body,"")));
                versions.Clear(); RestoreBodySettings(root); fits.Reset();
                foreach (var id in active.Keys.ToArray()) Remove(id);
                Enable(downloadCollection); status = "Updated the existing Aetherform body and restored collection settings.";
                nextPoll = 0; return;
            }
            if (download is { IsCompleted: true } finished)
            {
                download = null;
                var package = finished.GetAwaiter().GetResult();
                if (!collections.ContainsKey(downloadCollection))
                    status = "Body downloaded. Select a collection to install it.";
                else if (body != null && !bodyNeedsUpdate) Enable(downloadCollection);
                else Import(package, downloadCollection);
            }
            if (installing is Guid target)
            {
                if (body != null && !bodyNeedsUpdate) { RestoreBodySettings(root); installing = null; fits.Reset(); Enable(target); }
                else if (Environment.TickCount64 > deadline) { installing = null; bodyUpdateSettings = null; status = "Import timed out. Check the import in Penumbra."; }
            }
            fits.Update(root, body, profiles.RefitDisabled,profiles.RefitPriority);
            foreach (var id in active.Keys.Except(collections.Keys).ToArray()) active.Remove(id);
            foreach (var id in profiles.Applied.Keys.Where(collections.ContainsKey))
            {
                if (bank.Valid(profiles.Applied[id])) Sync(id);
                else Remove(id);
            }
        }
        catch (Exception ex) { Report(ex); nextPoll += 8000; }
    }

    private string? BodyVersion(string path)
    {
        if (!File.Exists(path)) return null;
        var modified = File.GetLastWriteTimeUtc(path);
        if (versions.TryGetValue(path, out var cached) && cached.LastWrite == modified) return cached.Version;
        using var meta = JsonDocument.Parse(File.ReadAllBytes(path));
        var installed = meta.RootElement.TryGetProperty("Version", out var version) && version.ValueKind == JsonValueKind.String ? version.GetString() : null;
        versions[path] = (modified, installed);
        return installed;
    }

    private void Install()
    {
        if (body != null && !bodyNeedsUpdate) { Enable(selected); return; }
        downloadCollection = selected;
        download = BodySetup.GetPackage(payloadDirectory, downloadLifetime.Token);
        status = "Preparing body package...";
        nextPoll = 0;
    }
    private void Import(string package, Guid collection)
    {
        bodyUpdateSettings = null;
        if (bodyNeedsUpdate && body != null)
        {
            bodyUpdateSettings = [];
            var read = pi.GetIpcSubscriber<Guid,string,string,bool,bool,int,
                (int,(bool,int,Dictionary<string,List<string>>,bool,bool)?)>("Penumbra.GetCurrentModSettingsWithTemp");
            foreach (var id in collections.Keys)
            {
                var result = read.InvokeFunc(id, body, "", false, false, 0);
                if (result.Item1 == 0 && result.Item2 is { Item4: false } value)
                    bodyUpdateSettings[id] = new(value.Item1, value.Item2,
                        value.Item3.ToDictionary(p => p.Key, p => p.Value.ToList()));
            }
        }
        if (bodyNeedsUpdate && body != null)
        {
            string root = pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc();
            updatingBody = body;
            string directory = body;
            var token = downloadLifetime.Token;
            bodyUpdate = Task.Run(() => BodyModUpdate.Apply(package, root, directory, payloadDirectory, token));
            status = "Updating the installed body..."; nextPoll = 0; return;
        }
        Check(pi.GetIpcSubscriber<string,int>("Penumbra.InstallMod.V5").InvokeFunc(package));
        installing = collection;
        deadline = Environment.TickCount64 + 300000;
        status = "Import queued. Complete any import prompt in Penumbra.";
    }
    private void RestoreBodySettings(string root)
    {
        if (bodyUpdateSettings == null || body == null) return;
        using var meta = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(root, body, "meta.json")));
        var options = meta.RootElement.GetProperty("Groups").EnumerateArray()
            .Where(g => g.TryGetProperty("Options", out _))
            .ToDictionary(g => g.GetProperty("Name").GetString()!,
                g => g.GetProperty("Options").EnumerateArray().Select(o => o.GetProperty("Name").GetString()!).ToHashSet());
        foreach (var (id, saved) in bodyUpdateSettings)
        {
            if (!collections.ContainsKey(id)) continue;
            foreach (var (group, choices) in saved.Options)
            {
                if (!options.TryGetValue(group, out var available)) continue;
                var upgraded = choices.Select(o => BodySetup.UpgradeOption(group, o)).Where(available.Contains).Distinct().ToArray();
                if (choices.Count != 0 && upgraded.Length == 0)
                {
                    // Removed slot omissions migrate to the authored default, never an old numeric index.
                    if (!choices.Contains("None")) continue;
                    var definition = meta.RootElement.GetProperty("Groups").EnumerateArray().First(g => g.GetProperty("Name").GetString() == group);
                    var defaults = definition.GetProperty("Options");
                    int index = definition.TryGetProperty("DefaultSettings", out var value) ? value.GetInt32() : 0;
                    upgraded = [defaults[index].GetProperty("Name").GetString()!];
                }
                Check(pi.GetIpcSubscriber<Guid,string,string,string,IReadOnlyList<string>,int>("Penumbra.TrySetModSettings.V5")
                    .InvokeFunc(id, body, "", group, upgraded));
            }
            Check(pi.GetIpcSubscriber<Guid,string,string,int,int>("Penumbra.TrySetModPriority.V5").InvokeFunc(id, body, "", saved.Priority));
            Check(pi.GetIpcSubscriber<Guid,string,string,bool,int>("Penumbra.TrySetMod.V5").InvokeFunc(id, body, "", saved.Enabled));
        }
        bodyUpdateSettings = null;
    }
    private void Enable(Guid id)
    {
        Check(pi.GetIpcSubscriber<Guid,string,string,bool,int>("Penumbra.TrySetMod.V5").InvokeFunc(id, body!, "", true));
        status = "Aetherform enabled in " + collections[id] + ".";
    }
    private void Sync(Guid id, bool requireBody = false)
    {
        var read = pi.GetIpcSubscriber<Guid,string,string,bool,bool,int,
            (int,(bool,int,Dictionary<string,List<string>>,bool,bool)?)>("Penumbra.GetCurrentModSettingsWithTemp");
        var settingsResult = body == null ? default : read.InvokeFunc(id, body, "", false, false, 0);
        if (settingsResult.Item1 != 0 || settingsResult.Item2 is not { Item1: true } values)
        {
            Remove(id);
            if (requireBody) throw new InvalidOperationException("Enable the Aetherform body in this collection first.");
            return;
        }
        var picks = profiles.Applied[id];
        var key = string.Join(",", picks);
        var priority = checked(values.Item2 + 1);
        if (active.TryGetValue(id, out var previous) && previous == (key, priority)) return;
        var files = bank!.Resolve(picks);
        if (previous.Priority != priority) Remove(id);
        Check(pi.GetIpcSubscriber<string,Guid,Dictionary<string,string>,string,int,int>("Penumbra.AddTemporaryMod.V5")
            .InvokeFunc(Tag, id, files, "", priority));
        active[id] = (key, priority);
    }
    private void Remove(Guid id)
    {
        if (!active.TryGetValue(id, out var previous)) return;
        var remove = pi.GetIpcSubscriber<string,Guid,int,int>("Penumbra.RemoveTemporaryMod.V5");
        if (remove.HasFunction) Check(remove.InvokeFunc(Tag, id, previous.Priority));
        active.Remove(id);
    }
    private static void Check(int result)
    {
        if (result is not (0 or 1)) throw new InvalidOperationException($"Penumbra returned error {result}.");
    }
    private void Apply()
    {
        profiles.Applied.TryGetValue(selected, out var prior);
        profiles.Applied[selected] = [..draft];
        try { Sync(selected, true); Save(); }
        catch
        {
            if (prior != null) { profiles.Applied[selected] = prior; Sync(selected); }
            else { profiles.Applied.Remove(selected); Remove(selected); }
            throw;
        }
        status = "Applied to " + collections[selected] + ". Redraw your character to preview.";
    }
    private void Report(Exception ex)
    {
        status = ex.Message;
        log.Warning(ex, "Aetherform operation failed.");
    }
    public void Dispose()
    {
        downloadLifetime.Cancel();
        framework.Update -= Tick;
        pi.GetIpcSubscriber<object>("Penumbra.Initialized").Unsubscribe(Reset);
        pi.UiBuilder.Draw -= Draw;
        pi.UiBuilder.OpenMainUi -= Open;
        pi.UiBuilder.OpenConfigUi -= Open;
        commands.RemoveHandler("/aetherform");
        foreach (var id in active.Keys.ToArray())
            try { Remove(id); } catch (Exception ex) { Report(ex); }
        if (bodyUpdate != null)
            try { bodyUpdate.GetAwaiter().GetResult().Dispose(); } catch (OperationCanceledException) { } catch (Exception ex) { log.Warning(ex,"Body update cancelled while unloading."); }
        downloadLifetime.Dispose();
        fits.Dispose();
        bank?.Dispose();
    }
}
