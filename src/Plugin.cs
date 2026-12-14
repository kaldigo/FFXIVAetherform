using System.Text.Json;
using Dalamud.Game.Command;
using Dalamud.Plugin;
using Dalamud.Plugin.Services;

namespace Aetherform;

internal sealed class Profiles
{
    public PresetBook Presets { get; set; } = new();
    // Recovery-only data from retired standalone-mod management. Never applied.
    public Dictionary<string, ModSnapshot> IntegrationBackups { get; set; } = [];
    public Dictionary<Guid, int[]> Applied { get; set; } = [];
    public Dictionary<Guid, Dictionary<string,List<string>>> Body { get; set; } = [];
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
    private readonly IObjectTable objects;
    private readonly IDataManager gameData;
    private readonly EquipRefits fits;
    private readonly string settings;
    private PhysicsBank? bank;
    private readonly string payloadDirectory, cacheDirectory;
    private readonly Profiles profiles;
    private readonly Dictionary<Guid, (string Key, int Priority)> active = [];
    private readonly Dictionary<Guid,(string Key,int Priority)> bodyActive=[];
    private const string BodyTag="Aetherform body preset";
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

    // Keep game-dependent resolution separate from collection publication.
    private readonly Func<string> currentLayout;
    private readonly Func<AetherPreset,string,Dictionary<string,string>?> resolveShape;

    private Task<PhysicsBank>? physicsLoad;
    public Plugin(IDalamudPluginInterface pi, IFramework framework, ICommandManager commands, IPluginLog log, ITextureProvider textures, IDataManager data, IObjectTable objects)
    {
        this.pi = pi;
        this.framework = framework;
        this.commands = commands;
        this.log = log;
        this.textures = textures;
        this.objects = objects;
        currentLayout=()=>Layout();
        resolveShape=ShapeFiles;
        gameData=data;
        var folder = pi.AssemblyLocation.DirectoryName!;
        
        var config = pi.GetPluginConfigDirectory();
        Directory.CreateDirectory(config);
        settings = Path.Combine(config, "profiles.json");
        profiles = File.Exists(settings) ? JsonSerializer.Deserialize<Profiles>(File.ReadAllText(settings))! : new();
        payloadDirectory = File.Exists(Path.Combine(folder, "physics.zip")) ? folder : Path.Combine(config, "payload");
        cacheDirectory = Path.Combine(config, "physics");
        fits = new(pi, data, objects, log, config, CollectionBody,AppearanceSource,CollectionMorph,PublishableFiles,CollectionSelection){RequestRedraw=RequestPlayerRedraw,LibraryEnabled=LibraryEnabled,LibraryShape=LibraryShape,WardrobeLayer=SwitchWardrobeLayer};
        InitializeAppearance(config);
        draft = [];
        shell.Close = () => visible = false;
        installationPage.SetCollapsed("advanced",true);
        installationPage.SetCollapsed("migration",true);
        commands.AddHandler("/aetherform", new CommandInfo((_, _) => Open()) { HelpMessage = "Open the Aetherform installer and physics builder." });
        pi.UiBuilder.Draw += Draw;
        pi.UiBuilder.OpenMainUi += Open;
        pi.UiBuilder.OpenConfigUi += Open;
        pi.GetIpcSubscriber<object>("Penumbra.Initialized").Subscribe(Reset);
        bodyReleaseCheck=BodySetup.AvailableRelease(downloadLifetime.Token);
        RegisterWardrobe();
        framework.Update += Tick;
    }

    private void Open() { visible = true; nextPoll = 0; }
    private void Reset() { stagedPreset=null;previewPlan=null;preparedBodies.Clear();preparingBodies.Clear();pendingCollections.Clear();pendingPlayer=false;redrawLimit=0; wardrobeContexts.Clear();wardrobeSession=Guid.NewGuid().ToString("N"); active.Clear();bodyActive.Clear(); appearanceCollections.Clear();appearancePublished.Clear(); appearanceRevision=appearancePending="";fits.Reset(); nextPoll = 0; }
    private void Save()
    {
        Aether.IO.AtomicFile.WriteAllText(settings,JsonSerializer.Serialize(profiles));
    }
    private void Select(Guid id)
    {
        selected = id;
        draft = profiles.Applied.TryGetValue(id, out var picks) && bank?.Valid(picks) == true ? [.. picks] : bank?.Defaults ?? [];
    }
    private void Tick(IFramework _)
    {

        try{FlushRedraws();}catch(Exception ex){Report(ex);}
        if (Environment.TickCount64 < nextPoll) return;
        nextPoll = Environment.TickCount64 + 2000;
        CleanupWardrobePreviews();
        try
        {
            PollBodyRelease();
            if (bank == null)
            {
                physicsLoad??=Task.Run(()=>new PhysicsBank(payloadDirectory,cacheDirectory),downloadLifetime.Token);
                if(!physicsLoad.IsCompleted){nextPoll=Environment.TickCount64+250;return;}
                bank=physicsLoad.GetAwaiter().GetResult();
                if (!profiles.Presets.Migrated) Select(selected);
            }
            var mods = pi.GetIpcSubscriber<Dictionary<string, string>>("Penumbra.GetModList");
            if (!mods.HasFunction) { collections.Clear(); active.Clear();bodyActive.Clear(); fits.Reset(); body = null; installedBodyVersion = null; bodyNeedsUpdate = false; return; }
            collections = pi.GetIpcSubscriber<Dictionary<Guid, string>>("Penumbra.GetCollections.V5").InvokeFunc();
            if (!collections.ContainsKey(selected))
            {
                var player = pi.GetIpcSubscriber<int,(bool,bool,(Guid,string))>("Penumbra.GetCollectionForObject.V5").InvokeFunc(0);
                Select(player.Item1 ? AppearanceSource(player.Item3.Item1) : Guid.Empty);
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
                .ThenByDescending(m => BodySetup.IsCurrentVersion(m.Version,bodyRelease.Version))
                .ThenByDescending(m => Version.TryParse(m.Version, out var value) ? value : new Version(0, 0))
                .ToArray();
            body = bodies.FirstOrDefault().Directory;
            installedBodyVersion = bodies.FirstOrDefault().Version;
            bodyNeedsUpdate = body != null && (!BodySetup.IsCurrentVersion(installedBodyVersion,bodyRelease.Version) ||
                installedBodyVersion == bodyRelease.Version && (!BodySetup.RequiredSlots(CachedCatalogue(Path.Combine(root,body))) || !NailExtension.IsPresent(CachedCatalogue(Path.Combine(root,body)))));
            if (bodyUpdate != null)
            {
                if (!bodyUpdate.IsCompleted) return;
                var completed = bodyUpdate; bodyUpdate = null;
                using var update = completed.GetAwaiter().GetResult();
                body = updatingBody!; updatingBody = null;
                FinishBodyUpdate(root,update);
                versions.Clear();LoadBodyChoices(root);fits.Reset();
                if (!automaticBodyUpdate && collections.ContainsKey(downloadCollection)) Enable(downloadCollection);
                RedrawCollections(collections.Keys);
                automaticBodyUpdate=false;
                status = "Updated the existing Aetherform body and restored collection settings.";
                nextPoll = 0; return;
            }
            if (download is { IsCompleted: true } finished)
            {
                download = null;
                var package = finished.GetAwaiter().GetResult();
                if (automaticBodyUpdate && body!=null && bodyNeedsUpdate) Import(package,downloadCollection);
                else if (!collections.ContainsKey(downloadCollection))
                    status = "Body downloaded. Select a collection to install it.";
                else if (body != null && !bodyNeedsUpdate) { if(!automaticBodyUpdate) Enable(downloadCollection); automaticBodyUpdate=false; }
                else Import(package, downloadCollection);
            }
            if (installing is Guid target)
            {
                if (body != null && !bodyNeedsUpdate) { RestoreBodySettings(root); installing = null; fits.Reset(); Enable(target); }
                else if (Environment.TickCount64 > deadline) { installing = null; bodyUpdateSettings = null; status = "Import timed out. Check the import in Penumbra."; }
            }
            LoadBodyChoices(root);
            if(bodyNeedsUpdate && bodyReleaseCheck==null && download==null && bodyUpdate==null && installing==null &&
                automaticBodyAttempts.Add(body+"|"+installedBodyVersion+"|"+bodyRelease.Version)) Install(true);
            fits.Update(root, body, profiles.RefitDisabled,profiles.RefitPriority);
            if(stagedPreset!=null)
            {
                ResumePreset();
                if(stagedPreset!=null){nextPoll=Environment.TickCount64+500;return;}
            }
            foreach(var id in active.Keys.Union(bodyActive.Keys).Except(collections.Keys).ToArray()){active.Remove(id);bodyActive.Remove(id);}
            var redraw=new List<Guid>();
            foreach (var id in profiles.Applied.Keys.Where(collections.ContainsKey))
            {
                if (bank.Valid(profiles.Applied[id])) {active.TryGetValue(id,out var prior);bodyActive.TryGetValue(id,out var priorBody);Sync(id);if((active.TryGetValue(id,out var now)&&prior!=now)||(bodyActive.TryGetValue(id,out var nowBody)&&priorBody!=nowBody))redraw.Add(id);}
                else Remove(id);
            }
            if(redraw.Count>0)RedrawCollections(redraw);
            PollAppearance(root);
            if(preparingBodies.Count>0 || appearanceJob!=null)nextPoll=Math.Min(nextPoll,Environment.TickCount64+750);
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

    private void Install(bool automatic=false)
    {
        automaticBodyUpdate=automatic;
        if (body != null && !bodyNeedsUpdate) { Enable(selected); return; }
        downloadCollection = selected;
        download = BodySetup.GetPackage(payloadDirectory, bodyRelease, downloadLifetime.Token);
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
        var catalog=new BodyConfiguration(CachedCatalogue(Path.Combine(root,body)));
        var notes=new List<string>();
        foreach(var (id,saved) in bodyUpdateSettings)
        {
            if(!collections.ContainsKey(id))continue;
            var migration=catalog.Migrate(profiles.Presets.Assignments.GetValueOrDefault(id) is {} assigned?profiles.Presets.Items[assigned].Body:saved.Options);
            SetBodyChoices(id,migration.Choices);
            profiles.Body[id]=BodyConfiguration.Copy(migration.Choices);
            notes.AddRange(migration.Changes.Select(c=>collections[id]+" / "+c));
            Check(pi.GetIpcSubscriber<Guid,string,string,int,int>("Penumbra.TrySetModPriority.V5").InvokeFunc(id,body,"",saved.Priority));
            Check(pi.GetIpcSubscriber<Guid,string,string,bool,int>("Penumbra.TrySetMod.V5").InvokeFunc(id,body,"",saved.Enabled));
        }
        bodyMigrationNotes=notes.ToArray();Save();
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
        var preset=profiles.Presets.Assignments.GetValueOrDefault(id) is {} presetId?profiles.Presets.Items[presetId]:null;
        string root=pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc(),folder=Path.Combine(root,body!);
        bool managed=ManagedBody.IsManaged(System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllBytes(Path.Combine(folder,"meta.json")))!.AsObject());
        if(managed&&preset==null){Remove(id);return;}
        if(managed)
        {
            SyncBody(id,folder,preset!,values.Item2);
            return;
        }
        RemoveBody(id);
        var key=Path.GetFullPath(root)+"|"+string.Join(",",picks);var priority=checked(values.Item2+1);
        if(active.TryGetValue(id,out var previous)&&previous==(key,priority))return;
        var files=bank!.Resolve(picks);if(previous.Priority!=priority)RemovePhysics(id);
        Check(pi.GetIpcSubscriber<string,Guid,Dictionary<string,string>,string,int,int>("Penumbra.AddTemporaryMod.V5").InvokeFunc(Tag,id,PublishableFiles(files),"",priority));
        active[id]=(key,priority);
    }
    private SyncedResources? stagedResources;
    private sealed record PreparedBody(string Key,Task<Dictionary<string,string>> Files,string Manipulations);
    private readonly Dictionary<Guid,PreparedBody> preparedBodies=[];
    private void SyncBody(Guid id,string folder,AetherPreset preset,int priority,bool prepareOnly=false)
    {
        string layout=currentLayout();
        if(layout==""){if(!prepareOnly)Remove(id);return;}
        var axes=ShapeRuntime.Axes(layout);
        string geometry=layout+JsonSerializer.Serialize(axes.Select(x=>ShapeRuntime.Pick(preset.Shapes,layout,x)))+
            ShapeRuntime.WeightMode(preset.Shapes,layout);
        string key=geometry+folder+"|"+JsonSerializer.Serialize(preset.Body)+JsonSerializer.Serialize(preset.Nails)+bodyDataRevision+"|"+preset.Customise?.Revision;
        string movement=geometry+JsonSerializer.Serialize(ShapeRuntime.Regions(preset.Shapes,layout).Select(x=>ShapeRuntime.Pick(preset.Shapes,layout,x)))+
            "|"+string.Join(",",preset.Physics.Skip(7));
        int motionPriority=checked(priority+1);
        bool sameBody=bodyActive.TryGetValue(id,out var previous)&&previous==(key,priority);
        bool sameMotion=active.TryGetValue(id,out var prior)&&prior==(movement,motionPriority);
        preparingBodies.Remove(id);
        if(sameBody&&sameMotion)return;
        var generated=resolveShape(preset,layout);
        if(generated==null)
        {
            // Do not flash back to vanilla while the next body is being prepared.
            preparingBodies.Add(id);
            return;
        }
        PreparedBody? prepared=null;
        if(!sameBody)
        {
            if(!preparedBodies.TryGetValue(id,out prepared)||prepared.Key!=key)
            {
                var catalogue=CachedCatalogue(folder);
                var resolved=ManagedBody.Resolve(catalogue,preset.Body,BodyVariantCount);
                var files=resolved.Paths(folder);
                ActivateLayout(resolved,layout);
                foreach(var pair in generated)
                    if(!pair.Key.EndsWith(".phyb",StringComparison.Ordinal))files[pair.Key]=pair.Value;
                // The generated surface pack also supplies undyed nail materials. Apply paint last.
                foreach(var pair in NailMaterials.Files(folder,catalogue,preset))files[pair.Key]=Path.Combine(folder,pair.Value!.GetValue<string>());
                var copy=preset.Copy();
                string root=Path.GetDirectoryName(folder)!,directory=Path.GetFileName(folder),config=pi.GetPluginConfigDirectory();
                var token=downloadLifetime.Token;
                var resources=stagedResources??=new();
                preparedBodies[id]=prepared=new(key,Task.Run(()=>
                {
                    var mapped=CustomiseMorphStore.ApplyForLayout(Path.Combine(config,"geometry-morphs"),files,copy.Customise,
                        path=>gameData.GetFile(path)?.Data??throw new FileNotFoundException(path),layout);
                    token.ThrowIfCancellationRequested();
                    return resources.Prepare(root,directory,config,mapped);
                },token),resolved.Manipulations());
            }
            if(!prepared.Files.IsCompleted){preparingBodies.Add(id);return;}
            if(!prepared.Files.IsCompletedSuccessfully){preparedBodies.Remove(id);prepared.Files.GetAwaiter().GetResult();}
        }
        if(prepareOnly)return;
        if(!sameMotion)
        {
            var motion=generated.Where(pair=>pair.Key.EndsWith(".phyb",StringComparison.Ordinal)).ToDictionary();
            if(motion.Count==0)throw new InvalidDataException("Missing regional movement files.");
            if(prior.Priority!=motionPriority)RemovePhysics(id);
            Check(pi.GetIpcSubscriber<string,Guid,Dictionary<string,string>,string,int,int>("Penumbra.AddTemporaryMod.V5").InvokeFunc(Tag,id,PublishableFiles(motion),"",motionPriority));
            active[id]=(movement,motionPriority);
        }
        if(sameBody)return;
        if(previous.Priority!=priority)RemoveBody(id);
        Check(pi.GetIpcSubscriber<string,Guid,Dictionary<string,string>,string,int,int>("Penumbra.AddTemporaryMod.V5").InvokeFunc(BodyTag,id,prepared!.Files.Result,prepared.Manipulations,priority));
        bodyActive[id]=(key,priority);
    }
    private void Remove(Guid id){preparingBodies.Remove(id);preparedBodies.Remove(id);RemoveBody(id);RemovePhysics(id);}
    private void RemoveBody(Guid id)
    {
        if(!bodyActive.TryGetValue(id,out var previous))return;
        var remove=pi.GetIpcSubscriber<string,Guid,int,int>("Penumbra.RemoveTemporaryMod.V5");if(remove.HasFunction)Check(remove.InvokeFunc(BodyTag,id,previous.Priority));bodyActive.Remove(id);
    }
    private void RemovePhysics(Guid id)
    {
        if(!active.TryGetValue(id,out var previous))return;
        var remove=pi.GetIpcSubscriber<string,Guid,int,int>("Penumbra.RemoveTemporaryMod.V5");if(remove.HasFunction)Check(remove.InvokeFunc(Tag,id,previous.Priority));active.Remove(id);
    }
    private static void Check(int result)
    {
        if (result is not (0 or 1)) throw new InvalidOperationException($"Penumbra returned error {result}.");
    }
    private void Report(Exception ex)
    {
        status = ex.GetBaseException().Message;
        presetError=status;
        presetErrorDetails=ex.ToString();
        log.Warning(ex, "Aetherform operation failed.");
    }
    public void Dispose()
    {
        DisposeWardrobe();
        downloadLifetime.Cancel();
        DisposeAppearance();
        framework.Update -= Tick;
        pi.GetIpcSubscriber<object>("Penumbra.Initialized").Unsubscribe(Reset);
        pi.UiBuilder.Draw -= Draw;
        pi.UiBuilder.OpenMainUi -= Open;
        pi.UiBuilder.OpenConfigUi -= Open;
        commands.RemoveHandler("/aetherform");
        foreach (var id in active.Keys.Union(bodyActive.Keys).ToArray())
            try { Remove(id); } catch (Exception ex) { Report(ex); }
        if (bodyUpdate != null)
            try { bodyUpdate.GetAwaiter().GetResult().Dispose(); } catch (OperationCanceledException) { } catch (Exception ex) { log.Warning(ex,"Body update cancelled while unloading."); }
        downloadLifetime.Dispose();
        fits.Dispose();
        if(bank!=null)bank.Dispose();
        else if(physicsLoad!=null)_=physicsLoad.ContinueWith(t=>{if(t.IsCompletedSuccessfully)t.Result.Dispose();else _=t.Exception;},TaskScheduler.Default);
    }
}
