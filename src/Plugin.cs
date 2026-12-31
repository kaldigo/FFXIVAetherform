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
    // The original opt-in was written as false even when never touched.
    // Only an explicit fallback selection should disable the new default.
    public bool UseLegacyShader {get;set;}
    public bool BakeLocalSkin=>!UseLegacyShader;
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
    private Guid selected;
    private Guid? installing,importedTarget;
    private readonly CancellationTokenSource downloadLifetime = new();
    private Task<string>? download;
    private Task<BodyModUpdate>? bodyUpdate;
    private string? updatingBody;
    private Guid downloadCollection;
    private long deadline, nextPoll;
    private string status = "";
    private readonly PluginWork background=new();
    private readonly ServiceAccess serviceAccess=new();
    private byte[]? ReadGameFile(string path)=>serviceAccess.Read(()=>gameData.GetFile(path)?.Data);
    private void Recover(Action restore)=>Recovery.Attempt(restore,ex=>log.Warning(ex,"Incomplete Aetherform recovery"));
    private readonly record struct ModState(bool Enabled,int Priority,Dictionary<string,List<string>> Options,bool Inherited,bool Temporary);
    private ModState? ReadSettings(Guid id,string directory,bool persistent=false)
    {
        var read=pi.GetIpcSubscriber<Guid,string,string,bool,bool,int,
            (int,(bool,int,Dictionary<string,List<string>>,bool,bool)?)>("Penumbra.GetCurrentModSettingsWithTemp");
        var result=ModSettings.Read(id,directory,persistent,read.InvokeFunc);
        Check(result.Item1);
        return result.Item2 is {} v?new ModState(v.Item1,v.Item2,v.Item3,v.Item4,v.Item5):null;
    }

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
        fits = new(pi, data, objects, log, config, CollectionBody,static id=>id,CollectionMorph,PublishableFiles,CollectionSelection){RequestRedraw=RequestPlayerRedraw,LibraryEnabled=LibraryEnabled,LibraryShape=LibraryShape,WardrobeLayer=SwitchWardrobeLayer};
        shapes.Workers=background;
        InitializeAppearance(config);
        shell.Close = () => visible = false;
        installationPage.SetCollapsed("advanced",true);
        installationPage.SetCollapsed("migration",true);
        commands.AddHandler("/aetherform", new CommandInfo((_, _) => Open()) { HelpMessage = "Open the Aetherform installer and physics builder." });
        pi.UiBuilder.Draw += Draw;
        pi.UiBuilder.OpenMainUi += Open;
        pi.UiBuilder.OpenConfigUi += Open;
        pi.GetIpcSubscriber<object>("Penumbra.Initialized").Subscribe(Reset);
        bodyReleaseCheck=background.Track(BodySetup.AvailableRelease(downloadLifetime.Token));
        RegisterWardrobe();
        pi.GetIpcProvider<string[]>("Aetherform.GetSyncResourceRoots.V1")
            .RegisterFunc(()=>SyncResources.Roots(config,appearance?.Root));
        pi.GetIpcProvider<long>("Aetherform.GetSyncRevision.V1").RegisterFunc(GetSyncRevision);
        framework.Update += Tick;
    }

    private string ModRoot()=>pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc();
    private void Open() { visible = true; nextPoll = 0; }
    private void Reset()
    {
        CancelStage();descriptors.Clear();cachedCatalogue=null;bodyCatalogPath="";
        preparedBodies.Clear();preparingBodies.Clear();redrawQueue.Clear();syncRevision.Reset();
        ResetWardrobe();
        active.Clear();bodyActive.Clear();ResetAppearance();
        fits.Reset();nextPoll=0;
    }
    private void Save()
    {
        Aether.IO.AtomicFile.WriteAllText(settings,JsonSerializer.Serialize(profiles));
    }
    private void Tick(IFramework _)
    {
        syncRevision.Tick();
        if(!diagnostics){UpdatePlugin();return;}
        long start=System.Diagnostics.Stopwatch.GetTimestamp();
        long allocated=GC.GetAllocatedBytesForCurrentThread();
        try{UpdatePlugin();}
        finally
        {
            double ms=System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            if(ms>=2)log.Debug("Aetherform update {Elapsed} ms, {Bytes} bytes, {Jobs} workers, {Reads} metadata reads, {Redraws} redraws",
                ms,GC.GetAllocatedBytesForCurrentThread()-allocated,background.Count,metadataReads,redraws);
        }
    }
    private readonly bool diagnostics=Environment.GetEnvironmentVariable("AETHERFORM_DIAGNOSTICS")=="1";
    private long metadataReads,redraws;
    private void UpdatePlugin()
    {

        AdvancePreparation();
        try{FlushRedraws();}catch(Exception ex){Report(ex);}
        if (Environment.TickCount64 < nextPoll) return;
        nextPoll = Environment.TickCount64 + 2000;
        try
        {
            if(installing!=null&&Environment.TickCount64>=deadline)
            {
                installing=null;
                bodyUpdateSettings=null;
                status="Import timed out. Check Penumbra or retry installation.";
            }
            CleanupWardrobePreviews();
            PollBodyRelease();
            if (bank == null)
            {
                physicsLoad??=Task.Run(()=>new PhysicsBank(payloadDirectory,cacheDirectory),downloadLifetime.Token);
                if(!physicsLoad.IsCompleted){nextPoll=Environment.TickCount64+250;return;}
                bank=physicsLoad.GetAwaiter().GetResult();
            }
            var mods = pi.GetIpcSubscriber<Dictionary<string, string>>("Penumbra.GetModList");
            if (!mods.HasFunction) { collections.Clear(); active.Clear();bodyActive.Clear(); fits.Reset(); body = null; installedBodyVersion = null; bodyNeedsUpdate = false; return; }
            collections = pi.GetIpcSubscriber<Dictionary<Guid, string>>("Penumbra.GetCollections.V5").InvokeFunc();
            if (!collections.ContainsKey(selected))
            {
                var player = pi.GetIpcSubscriber<int,(bool,bool,(Guid,string))>("Penumbra.GetCollectionForObject.V5").InvokeFunc(0);
                selected=player.Item1?player.Item3.Item1:Guid.Empty;
            }
            var root = ModRoot();
            if(bodyUpdate is {IsCompleted:false})return;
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
            missingCatalogue=body!=null&&Describe(Path.Combine(root,body)) is {Managed:true} descriptor&&!File.Exists(descriptor.Catalogue);
            if(missingCatalogue)
            {
                cachedCatalogue=null;bodyCatalog=null;bodyCatalogPath="";
                if(installing is {} imported)
                {
                    installing=null;importedTarget=imported;
                    status="Body imported. Restoring missing body options…";
                }
            }
            try
            {
                bodyNeedsUpdate = body != null && (missingCatalogue||!BodySetup.IsCurrentVersion(installedBodyVersion,bodyRelease.Version) ||
                    installedBodyVersion == bodyRelease.Version && (!BodySetup.RequiredSlots(CachedCatalogue(Path.Combine(root,body))) || !NailExtension.IsPresent(CachedCatalogue(Path.Combine(root,body)))));
            }
            catch(IOException ex)when(waitingForSettings&&Aether.IO.AtomicFile.IsSharingViolation(ex))
            {
                // A locked catalogue can prevent this poll reaching ResumePreset.
                if(Environment.TickCount64>stageDeadline)ResumePreset();
                nextPoll=Environment.TickCount64+500;
                return;
            }
            if (bodyUpdate != null)
            {
                var completed = bodyUpdate; bodyUpdate = null;
                using var update = completed.GetAwaiter().GetResult();
                body = updatingBody!; updatingBody = null;
                descriptors.Clear();cachedCatalogue=null;
                if(update.CatalogueOnly)
                {
                    update.Complete(()=>{_ = new BodyConfiguration(CachedCatalogue(Path.Combine(root,body)));});
                    bodyUpdateSettings=null;
                }
                else FinishBodyUpdate(root,update);
                missingCatalogue=false;bodyNeedsUpdate=false;
                repairTarget="";repairAttempts=0;
                failedPreparation=null;preparationStatus="";
                migratedSources.Clear();preparedBooks.Clear();preparedActive.Clear();preparedFits.Clear();standaloneKeys.Clear();
                descriptors.Clear();LoadBodyChoices(root);fits.Reset();
                if(importedTarget is {} requested&&collections.ContainsKey(requested))Enable(requested);
                else if (!automaticBodyUpdate && collections.ContainsKey(downloadCollection)) Enable(downloadCollection);
                importedTarget=null;
                RedrawCollections(collections.Keys);
                automaticBodyUpdate=false;
                status=update.CatalogueOnly?"Restored the missing Aetherform body catalogue.":"Updated the existing Aetherform body and restored collection settings.";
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
                if(bodyUpdate!=null)return;
            }
            if (installing is Guid target)
            {
                if (body != null && !bodyNeedsUpdate) { RestoreBodySettings(root); installing = null; fits.Reset(); Enable(target); }

            }
            if(missingCatalogue)
            {
                if(installedBodyVersion!=bodyRelease.Version&&BodySetup.IsCurrentVersion(installedBodyVersion,bodyRelease.Version))
                {
                    status="A newer body is missing its catalogue. Update Aetherform to a matching release.";
                    return;
                }
                RepairBodyIfNeeded();
                if(!Busy)status=repairAttempts>=3?"Body repair failed three times. Use Update installed body to retry.":"Missing body options. Waiting to retry repair…";
                return;
            }
            if(!bodyNeedsUpdate){repairTarget="";repairAttempts=0;}
            LoadBodyChoices(root);
            RepairBodyIfNeeded();
            FinishAppearanceLoad();
            // EquipRefits reads collection body/morph settings during Capture. Restore
            // the player's active selection before either foreground or library work.
            var fitReady=true;
            if(body!=null&&File.Exists(Path.Combine(root,body,"prepared-v1.json")))
            {
                if(appearanceLoad!=null){nextPoll=Environment.TickCount64+250;return;}
                var (valid,_,(playerId,_))=pi.GetIpcSubscriber<int,(bool,bool,(Guid,string))>("Penumbra.GetCollectionForObject.V5").InvokeFunc(0);
                if(valid&&playerId!=Guid.Empty)
                    fitReady=Book(playerId)==null||!preparedActive.Contains(playerId)||preparedBooks.ContainsKey(playerId);
            }
            QueueBodyMigration();
            if(fitReady)fits.Update(root, body, profiles.RefitDisabled,profiles.RefitPriority);
            if(stagedPreset!=null)
            {
                ResumePreset();
                if(stagedPreset!=null){nextPoll=Environment.TickCount64+500;return;}
            }
            foreach(var id in active.Keys.Union(bodyActive.Keys).Union(preparingBodies).Union(preparedBodies.Keys).Except(collections.Keys).ToArray())
            {active.Remove(id);bodyActive.Remove(id);preparingBodies.Remove(id);preparedBodies.Remove(id);}

            foreach (var id in profiles.Applied.Keys.Where(collections.ContainsKey))
            {
                var prior=active.GetValueOrDefault(id);
                var priorBody=bodyActive.GetValueOrDefault(id);
                try{if(bank.Valid(profiles.Applied[id]))Sync(id);else Remove(id);}
                finally
                {
                    if(prior!=active.GetValueOrDefault(id)||priorBody!=bodyActive.GetValueOrDefault(id))RedrawCollection(id);
                }
            }
            PollAppearance(root);
            if(preparingBodies.Count>0 || appearanceJobs.Count>0 || waitingForAppearance.Count>0)nextPoll=Math.Min(nextPoll,Environment.TickCount64+750);
        }
        catch (Exception ex) { Report(ex); nextPoll += 8000; }
    }

    private string? BodyVersion(string path)
    {
        if (!File.Exists(path)) return null;
        return Describe(Path.GetDirectoryName(path)!).Metadata["Version"]?.GetValue<string>();
    }

    private void Install(bool automatic=false)
    {
        if(missingCatalogue&&installedBodyVersion!=bodyRelease.Version&&BodySetup.IsCurrentVersion(installedBodyVersion,bodyRelease.Version))
        {
            status="Update Aetherform to match the installed body version before repairing.";
            return;
        }
        if(!automatic){repairAttempts=0;retryBodyAt=0;}
        automaticBodyUpdate=automatic;
        if (body != null && !bodyNeedsUpdate) { Enable(selected); return; }
        downloadCollection = selected;
        download = background.Track(BodySetup.GetPackage(payloadDirectory, bodyRelease, downloadLifetime.Token));
        status = "Preparing body package...";
        nextPoll = 0;
    }
    private void Import(string package, Guid collection)
    {
        bodyUpdateSettings = null;
        if (bodyNeedsUpdate && body != null)
        {
            bodyUpdateSettings = [];
            foreach (var id in collections.Keys)
            {
                if (ReadSettings(id,body,true) is {Inherited:false,Temporary:false} value)
                    bodyUpdateSettings[id] = new(value.Enabled, value.Priority,
                        value.Options.ToDictionary(p => p.Key, p => p.Value.ToList()));
            }
        }
        if (bodyNeedsUpdate && body != null)
        {
            string root = ModRoot();
            updatingBody = body;
            string directory = body;
            var token = downloadLifetime.Token;
            var presets=CopyBook(profiles.Presets);
            bodyUpdate = Task.Run(() => BodyModUpdate.Apply(package, root, directory, payloadDirectory, token,presets));
            status = "Updating the installed body..."; nextPoll = 0; return;
        }
        Check(pi.GetIpcSubscriber<string,int>("Penumbra.InstallMod.V5").InvokeFunc(package));
        importedTarget=null;
        installing = collection;
        deadline = Environment.TickCount64 + 300000;
        status = "Import queued. Complete any import prompt in Penumbra.";
    }
    private void RestoreBodySettings(string root)
    {
        if (bodyUpdateSettings == null || body == null) return;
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
        if(body==null||ReadSettings(id,body) is not {Enabled:true} values)
        {
            Remove(id);
            if (requireBody) throw new InvalidOperationException("Enable the Aetherform body in this collection first.");
            return;
        }
        if(Book(id)!=null&&preparedActive.Contains(id))return;
        var picks = profiles.Applied[id];
        var preset=profiles.Presets.Assignments.GetValueOrDefault(id) is {} presetId?profiles.Presets.Items[presetId]:null;
        string root=ModRoot(),folder=Path.Combine(root,body!);
        bool managed=Describe(folder).Managed;
        if(managed&&preset==null){Remove(id);return;}
        if(managed)
        {
            SyncBody(id,folder,preset!,values.Priority);
            return;
        }
        RemoveBody(id);
        var key=Path.GetFullPath(root)+"|"+string.Join(",",picks);var priority=checked(values.Priority+1);
        if(active.TryGetValue(id,out var previous)&&previous==(key,priority))return;
        var files=bank!.Resolve(picks);if(previous.Priority!=priority)RemovePhysics(id);
        var published=PublishableFiles(files);
        Check(pi.GetIpcSubscriber<string,Guid,Dictionary<string,string>,string,int,int>("Penumbra.AddTemporaryMod.V5").InvokeFunc(Tag,id,published,"",priority));
        AppearanceTrace.Published(id,"physics",published,priority);
        active[id]=(key,priority);
    }
    private SyncedResources? stagedResources;
    private sealed record PreparedBody(string Key,Task<Dictionary<string,string>> Files,string Manipulations);
    private readonly Dictionary<Guid,PreparedBody> preparedBodies=[];
    private void SyncBody(Guid id,string folder,AetherPreset preset,int priority,bool prepareOnly=false)
    {
        string layout=currentLayout();
        if(layout==""){preparingBodies.Remove(id);if(!prepareOnly)Remove(id);return;}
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
                preparedBodies[id]=prepared=new(key,background.Track(Task.Run(()=>
                {
                    var mapped=CustomiseMorphStore.ApplyForLayout(Path.Combine(config,"geometry-morphs"),files,copy.Customise,
                        path=>{token.ThrowIfCancellationRequested();return ReadGameFile(path)??throw new FileNotFoundException(path);},layout);
                    token.ThrowIfCancellationRequested();
                    return resources.Prepare(root,directory,config,mapped);
                },token)),resolved.Manipulations());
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
            var published=PublishableFiles(motion);
            Check(pi.GetIpcSubscriber<string,Guid,Dictionary<string,string>,string,int,int>("Penumbra.AddTemporaryMod.V5").InvokeFunc(Tag,id,published,"",motionPriority));
            AppearanceTrace.Published(id,"physics",published,motionPriority);
            active[id]=(movement,motionPriority);
        }
        if(sameBody)return;
        if(previous.Priority!=priority)RemoveBody(id);
        Check(pi.GetIpcSubscriber<string,Guid,Dictionary<string,string>,string,int,int>("Penumbra.AddTemporaryMod.V5").InvokeFunc(BodyTag,id,prepared!.Files.Result,prepared.Manipulations,priority));
        AppearanceTrace.Published(id,"body",prepared.Files.Result,priority,prepared.Manipulations);
        bodyActive[id]=(key,priority);
    }
    private void Remove(Guid id)
    {
        preparingBodies.Remove(id);preparedBodies.Remove(id);
        try{RemoveBody(id);}finally{RemovePhysics(id);}
    }
    private void RemoveBody(Guid id)
    {
        if(!bodyActive.TryGetValue(id,out var previous))return;
        var remove=pi.GetIpcSubscriber<string,Guid,int,int>("Penumbra.RemoveTemporaryMod.V5");if(remove.HasFunction){Check(remove.InvokeFunc(BodyTag,id,previous.Priority));AppearanceTrace.Record("removed",()=>new {collection=AppearanceTrace.Digest(id.ToString()),layer="body"});}
        bodyActive.Remove(id);
    }
    private void RemovePhysics(Guid id)
    {
        if(!active.TryGetValue(id,out var previous))return;
        var remove=pi.GetIpcSubscriber<string,Guid,int,int>("Penumbra.RemoveTemporaryMod.V5");if(remove.HasFunction){Check(remove.InvokeFunc(Tag,id,previous.Priority));AppearanceTrace.Record("removed",()=>new {collection=AppearanceTrace.Digest(id.ToString()),layer="physics"});}
        active.Remove(id);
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
        unloading=true;CancelPreparation();
        Recover(downloadLifetime.Cancel);
        serviceAccess.Close();
        framework.Update -= Tick;
        Recover(()=>pi.GetIpcSubscriber<object>("Penumbra.Initialized").Unsubscribe(Reset));
        pi.UiBuilder.Draw -= Draw;
        pi.UiBuilder.OpenMainUi -= Open;
        pi.UiBuilder.OpenConfigUi -= Open;
        Recover(()=>commands.RemoveHandler("/aetherform"));
        Recover(()=>pi.GetIpcProvider<long>("Aetherform.GetSyncRevision.V1").UnregisterFunc());
        Recover(()=>pi.GetIpcProvider<string[]>("Aetherform.GetSyncResourceRoots.V1").UnregisterFunc());
        Recover(DisposeWardrobe);
        Recover(DisposeAppearance);
        foreach (var id in active.Keys.Union(bodyActive.Keys).ToArray())
            try { Remove(id); } catch (Exception ex) { Report(ex); }
        if (bodyUpdate != null)
            try { bodyUpdate.GetAwaiter().GetResult().Dispose(); } catch (OperationCanceledException) { } catch (Exception ex) { log.Warning(ex,"Body update cancelled while unloading."); }
        var lifetime=downloadLifetime;
        _=background.Drain().ContinueWith(t=>{_=t.Exception;lifetime.Dispose();},TaskScheduler.Default);
        Recover(fits.Dispose);
        if(bank!=null)bank.Dispose();
        else if(physicsLoad!=null)_=physicsLoad.ContinueWith(t=>{if(t.IsCompletedSuccessfully)t.Result.Dispose();else _=t.Exception;},TaskScheduler.Default);
    }
}
