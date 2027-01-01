using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Aetherform.Geometry;
using Dalamud.Plugin;
using Dalamud.Plugin.Services;

namespace Aetherform;

internal sealed partial class EquipRefits : IDisposable
{
    internal required Action RequestRedraw {get;init;}
    private readonly AppearanceBook.ModelCheck preparedModels=new();
    private string synced="";
    private int priority;
    private static readonly Regex Equipment = new(@"^chara/equipment/e(?<set>\d{4})/model/c(?<race>\d{4})e\k<set>(?<slot>_top|_dwn|_glv|_sho)\.mdl$", RegexOptions.Compiled);
    private static readonly Dictionary<string,string> Groups = new()
    {
        ["_top"] = "Chest - Smallclothes", ["_dwn"] = "Legs - Smallclothes",
        ["_glv"] = "Hands - Smallclothes", ["_sho"] = "Feet - Smallclothes",
    };

    private readonly IDalamudPluginInterface pi;
    private readonly IDataManager data;
    private readonly IObjectTable objects;
    private readonly IPluginLog log;
    private readonly string cache;
    private readonly string familyCache;
    private readonly ClassificationStore classifications;
    internal string ShapePython()=>runtime.ShapePython();
    private readonly RuntimeRefitService runtime;
    private readonly RefitRigResources rigResources=new();
    private readonly CustomFitStore customFits;
    private CustomFitLibrary customCurrent=CustomFitLibrary.Empty;
    private readonly string gameVersion;
    private string manifestPath = "";
    private DateTime manifestTime;
    private Dictionary<string,Dictionary<string,string>> choices = [];
    private readonly Dictionary<string,string> defaults = [];
    private readonly RefitDeclines failures = new();
    internal bool HasDeclined=>failures.Any;
    private sealed record Item(string Path, string Output, string Slot, ushort Race, ClassificationStore.Entry Classification,
        FamilyRefit.Input? Family = null,string CustomRevision="",RuntimeRefitService.Entry? Runtime=null)
    {
        internal string Revision => Family?.Revision ?? Hash(Classification.Revision+CustomRevision+Runtime?.Revision);
    }
    private Dictionary<string,string> installed = [];
    private Dictionary<string,(bool Enabled,int Priority,Dictionary<string,List<string>> Options,bool Inherited,bool Temporary)> collectionSettings = [];
    private readonly Dictionary<(string Directory,string Path),FamilyRefit.Input?> familySources = [];
    private readonly Dictionary<string,FamilyRefit.Input?> winningFamilySources = [];
    private readonly Dictionary<string,IReadOnlyDictionary<string,string>> resolvedSources = [];
    private string? sourceBodyRevision;
    private readonly Dictionary<string,(long Checked,string Revision)> sourceRevisions = [];
    private sealed record Snapshot(Guid Collection, string Root, string Shape, Dictionary<string,string> Targets,
        string ChestOption, string LegOption, string[] LegOptions, string BodyDirectory, string Preset, Item[] Items, string Key,CustomFitLibrary Custom,RefitRigResources.Captured Rig,BodyGeometryMorph? Morph=null);
    private sealed record VariantFit(string Id,string Name,string Model);
    private sealed record Fit(Item Item, string Model,IReadOnlyList<VariantFit>? Variants=null);
    private sealed record Export(string Directory, FamilyRefit.Input Source, int Priority);
    private sealed record Batch(Snapshot Inputs, List<Fit> Fits, List<Export> Exports, List<(string Item, string Reason)> Errors);
    private Task<Batch>? job;
    internal bool PreparingEquipped => job!=null&&!libraryJob;
    private CancellationTokenSource? jobStop;
    private string? jobKey;
    private readonly CancellationTokenSource stop = new();
    private Func<int,int,string?>? names;
    private string committed = "";
    private readonly HashSet<Guid> migrated = [];
    private readonly HashSet<string> organizedRefitMods = [];
    private readonly RefitPlacements placements=new();
    public string Status { get; private set; } = "";
    private readonly RefitQueue queue = new();
    internal RefitQueue.View Queue => queue.Snapshot;
    private IGrouping<string,Item>[] FamilyQueue(Snapshot request) => request.Items.Where(i => i.Family != null)
        .GroupBy(i => i.Family!.Directory, StringComparer.OrdinalIgnoreCase)
        .OrderBy(g => ModelCost(g.Key)).ThenBy(g => g.Key, StringComparer.OrdinalIgnoreCase).ToArray();
    private static int ModelCost(string directory) { try { return StandaloneRefit.ModelCount(directory); } catch { return int.MaxValue; } }
    private string ItemLabel(Item item)
    {
        int category = item.Slot switch { "_top" => 4, "_glv" => 5, "_dwn" => 7, "_sho" => 8, _ => 0 };
        return names?.Invoke(category, int.Parse(Equipment.Match(item.Path).Groups["set"].Value)) ?? Path.GetFileNameWithoutExtension(item.Path);
    }

    private readonly Func<Guid,Dictionary<string,List<string>>?> configuredBody;
    private readonly Func<Guid,Guid> sourceCollection;
    private readonly Func<Guid,(bool Testing,ShapeRefit? Fit)> configuredSelection;
    private readonly Func<Guid,BodyGeometryMorph?> configuredMorph;
    private readonly Func<IReadOnlyDictionary<string,string>,Dictionary<string,string>>? publishable;
    public EquipRefits(IDalamudPluginInterface pi, IDataManager data, IObjectTable objects, IPluginLog log, string config,Func<Guid,Dictionary<string,List<string>>?> configuredBody,Func<Guid,Guid>? sourceCollection=null,Func<Guid,BodyGeometryMorph?>? configuredMorph=null,Func<IReadOnlyDictionary<string,string>,Dictionary<string,string>>? publishable=null,Func<Guid,(bool Testing,ShapeRefit? Fit)>? selection=null)
    {
        this.pi = pi; this.data = data; this.objects = objects; this.log = log;
        classifications = new(config, message => log.Warning("{Message}",message));
        this.configuredBody=configuredBody;
        this.sourceCollection=sourceCollection??(id=>id);
        this.configuredMorph=configuredMorph??(_=>null);
        this.publishable=publishable;configuredSelection=selection??(_=>(false,null));
        runtime = new(config,message=>log.Warning("{Message}",message),pi.AssemblyLocation.DirectoryName!,NativeVisibilityStates);
        customFits=new(config,message=>log.Warning("{Message}",message));
        cache = VanillaToAetherform.Cache(config);
        familyCache=Path.Combine(config,"refits","YAB-Rue","Aetherform");
        var versionFile = Path.Combine(data.GameData.DataPath.FullName, "..", "ffxivgame.ver");
        gameVersion = File.Exists(versionFile) ? File.ReadAllText(versionFile).Trim() : data.GameData.DataPath.LastWriteTimeUtc.Ticks.ToString();
    }

    private static string Hash(string input) => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(input)));
    private static string Bare(string slot) => VanillaToAetherform.Bare(slot);
    private string VanillaRevision(string stem)
    {
        string path=$"chara/equipment/e{stem.Substring(6,4)}/model/{stem}.mdl";
        var revision=classifications.Get(path).Revision;var custom=customCurrent.Revision([path]);
        return Hash(revision+custom+runtime.Get(path).Revision);
    }
    private static bool GeneratedFit(string directory) => directory.StartsWith("AF Vanilla Fit ",StringComparison.Ordinal) ||
        directory.StartsWith(StandaloneRefit.Prefix,StringComparison.Ordinal) || directory.StartsWith("AF Family Fit ",StringComparison.Ordinal) || directory.StartsWith("Vanilla to Aetherform ",StringComparison.Ordinal);

    private void ReadChoices(string folder)
    {
        var path = ManagedBody.CataloguePath(folder);
        var stamp = File.GetLastWriteTimeUtc(path);
        if (manifestPath == path && manifestTime == stamp) return;
        var found = new Dictionary<string,Dictionary<string,string>>();
        using var doc = JsonDocument.Parse(ManagedBody.ReadCatalogue(folder).ToJsonString());
        foreach (var (slot, groupName) in Groups)
        {
            var group = doc.RootElement.GetProperty("Groups").EnumerateArray().First(g => g.GetProperty("Name").GetString() == groupName);
            var options = group.GetProperty("Options");
            var list = new Dictionary<string,string>();
            foreach (var option in options.EnumerateArray())
                if (option.TryGetProperty("Files", out var files) && files.TryGetProperty(Bare(slot), out var file))
                    list.Add(option.GetProperty("Name").GetString()!, Path.Combine(folder, file.GetString()!));
            found[slot] = list;
            defaults[slot] = options[group.TryGetProperty("DefaultSettings", out var setting) ? setting.GetInt32() : 0].GetProperty("Name").GetString()!;
        }
        choices = found; manifestPath = path; manifestTime = stamp;
    }

    public void Update(string root, string? body, HashSet<Guid> disabled,int configuredPriority)
    {
        priority=configuredPriority;
        customFits.Poll();customCurrent=customFits.Current;
        classifications.Poll();runtime.Poll();
        RetryMissingSizes(Environment.TickCount64);
        var current = Capture(root, body, disabled, out bool drawing);
        if (drawing) return;
        bool idle=current!=null && (current.Items.Length==0 || current.Key==committed) && LibraryEnabled(current.Collection);
        if(libraryJob)
        {
            bool valid=idle && libraryOwner==current!.Collection && libraryRoot==root && libraryRig==current.Rig.Revision;
            if(!valid)jobStop?.Cancel();
            if(!job!.IsCompleted)return;
            try
            {
                var result=job.GetAwaiter().GetResult();
                if(valid && !jobStop!.IsCancellationRequested)
                {
                    Install(result,true);
                    foreach(var (path,reason) in result.Errors)log.Warning("Library refit skipped {Path}: {Reason}",path,reason);
                    if(result.Errors.Count!=0)libraryErrors++;
                    examined.Add(result.Inputs.Key);
                    AdvanceLibrary();
                }
            }
            catch(OperationCanceledException) when(jobStop!.IsCancellationRequested){}
            catch(Exception ex){log.Warning(ex,"Could not publish library fit");libraryErrors++;AdvanceLibrary();}
            finally{libraryJob=false;job=null;jobStop?.Dispose();jobStop=null;jobKey=null;queue.Clear();}
        }
        if(!idle)LibraryStatus="";
        if (job != null && jobKey != current?.Key) jobStop?.Cancel();

        if (job is { IsCompleted: true })
        {
            try
            {
                var batch = job.GetAwaiter().GetResult();
                if (jobStop?.IsCancellationRequested == false && batch.Inputs.Key == current?.Key)
                {
                    Install(batch);
                    foreach (var (path, reason) in batch.Errors)
                        log.Warning("Automatic refit skipped {Path}: {Reason}", path, reason);
                }
            }
            catch (OperationCanceledException) when (jobStop?.IsCancellationRequested == true) { }
            finally { job = null; jobStop?.Dispose(); jobStop = null; jobKey = null; queue.Clear(); }
        }
        if (current == null) { Status = ""; committed=""; if(job == null) queue.Clear(); return; }
        if(idle && job==null)
        {
            Status="";
            try{ProcessLibrary(current);}
            catch(Exception ex){LibraryStatus="Library paused: "+ex.GetBaseException().Message;}
            return;
        }
        if (current.Items.Length == 0)
        {
            committed="";
            Status = "Penumbra is applying the available fits.";
            return;
        }
        if (current.Key == committed || job != null) return;
        Status = current.Items.Any(i=>i.Family!=null) ? "Fitting gear and option variants…" : "Fitting equipped gear…";
        jobStop = CancellationTokenSource.CreateLinkedTokenSource(stop.Token);
        jobKey = current.Key;
        var token = jobStop.Token;
        names ??= GarmentFit.ItemLookup(data,log);
        job = Task.Run(() => Generate(current, token), token);
    }

    private Snapshot? Capture(string root, string? body, HashSet<Guid> disabled, out bool drawing)
    {
        drawing = false;
        var player = objects.LocalPlayer;
        if (player == null) return null;
        var (valid, _, (id, _)) = pi.GetIpcSubscriber<int,(bool,bool,(Guid,string))>("Penumbra.GetCollectionForObject.V5").InvokeFunc(0);
        if (!valid || id == Guid.Empty) return null;
        id=sourceCollection(id);
        Snapshot? Inactive()
        {
            var (code,settings)=pi.GetIpcSubscriber<Guid,bool,bool,int,
                (int,Dictionary<string,(bool,int,Dictionary<string,List<string>>,bool,bool)>?)>("Penumbra.GetAllModSettings")
                .InvokeFunc(id,false,false,0);
            if(code==0&&settings!=null){collectionSettings=settings;SyncOptions(root,id,null,null);}
            return null;
        }
        if(body==null || disabled.Contains(id))return Inactive();
        var (testing,selection)=configuredSelection(id);
        if(testing?selection==null:player.Customize[1]!=1)return Inactive();
        ushort wearerRace = VanillaToAetherform.Race(player.Customize[0], player.Customize[4]);
        if(wearerRace==0) return Inactive();
        if(selection!=null&&selection.Race!=201)wearerRace-=100;
        var (code, setting) = pi.GetIpcSubscriber<Guid,string,string,bool,bool,int,
            (int,(bool,int,Dictionary<string,List<string>>,bool,bool)?)>("Penumbra.GetCurrentModSettingsWithTemp").InvokeFunc(id, body, "", false, false, 0);
        if (code != 0 || setting is not { Item1: true } effective) return Inactive();
        ReadChoices(Path.Combine(root,body));
        var bodySettings=ManagedBody.IsManaged(System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllBytes(Path.Combine(root,body,"meta.json")))!.AsObject())?configuredBody(id):effective.Item3;
        if(bodySettings==null)return Inactive();
        var targets = new Dictionary<string,string>();
        var labels = new Dictionary<string,string>();
        foreach (var (slot, group) in Groups)
        {
            var selected = BodySelection.Replacement(group) is {} replace&&!BodySelection.Enabled(bodySettings,replace)?BodySelection.Game:bodySettings.GetValueOrDefault(group)?.FirstOrDefault() ?? defaults[slot];
            if (choices[slot].TryGetValue(selected, out var path)) targets[slot] = path;
            if (slot is "_top" or "_dwn") labels[slot] = selected;
        }
        var morph=configuredMorph(id);
        var rigs=rigResources.Capture(path=>Resolved(id,path));
        string shape,preset;string[] legs;
        if(selection!=null)
        {
            targets=ShapeTargets(selection);
            var visible=ShapeTargets(selection,true);
            Dictionary<string,string>? published=null;
            bool Matches(string actual,string part)
            {
                if(preparedModels.Matches(Path.Combine(root,body),actual,visible[part]))return true;
                published??=publishable?.Invoke(visible)??visible;
                return VanillaToAetherform.SameFile(actual,published[part]);
            }
            foreach(var part in visible.Keys)
            {
                if(!Matches(Resolved(id,selection.Bare(part)),part))return Inactive();
                string racial=VanillaToAetherform.Bare(part,wearerRace);
                string actual=Resolved(id,racial);
                if(!actual.Equals(racial,StringComparison.OrdinalIgnoreCase)&&!Matches(actual,part))return Inactive();
            }
            legs=[];
            (shape,preset)=ShapeIdentity(selection,rigs.Revision);
            labels["_top"]=labels["_dwn"]=selection.Layout;
        }
        else
        {
            var supplied=CustomiseMorphStore.RefitTargets(Path.Combine(pi.GetPluginConfigDirectory(),"geometry-morphs"),targets,morph,wearerRace,path=>Resolved(id,path),publishable);
            if(supplied==null)return Inactive();
            targets=supplied;
            legs=bodySettings.GetValueOrDefault("Leg Options")?.Order().ToArray() ?? [];
            shape=Hash("Vanilla/Aetherform/native-skin-v2|" + rigs.Revision + "|" + gameVersion + "|" + string.Join('|', legs) + "|" +
                RefitContent.Targets(targets));
            preset=string.Join(" / ",new[]{labels["_top"],labels["_dwn"]}.Concat(legs));
        }
        installed = pi.GetIpcSubscriber<Dictionary<string,string>>("Penumbra.GetModList").InvokeFunc();
        var (settingsCode,allSettings) = pi.GetIpcSubscriber<Guid,bool,bool,int,
            (int,Dictionary<string,(bool,int,Dictionary<string,List<string>>,bool,bool)>?)>("Penumbra.GetAllModSettings")
            .InvokeFunc(id,false,false,0);
        if(settingsCode!=0 || allSettings==null) return Inactive();
        collectionSettings=allSettings;
        familySources.Clear();
        winningFamilySources.Clear();
        resolvedSources.Clear();
        sourceBodyRevision=null;
        var tree = pi.GetIpcSubscriber<ushort[],Dictionary<string,HashSet<string>>?[]>("Penumbra.GetGameObjectResourcePaths.V5")
            .InvokeFunc([0]).FirstOrDefault();
        var wornFits=tree?.Where(row=>Path.IsPathFullyQualified(row.Key)&&row.Value.Any(p=>p.EndsWith("_top.mdl",StringComparison.OrdinalIgnoreCase)||p.EndsWith("_dwn.mdl",StringComparison.OrdinalIgnoreCase)||p.EndsWith("_glv.mdl",StringComparison.OrdinalIgnoreCase)||p.EndsWith("_sho.mdl",StringComparison.OrdinalIgnoreCase)))
            .Select(row=>Path.GetRelativePath(root,row.Key).Split(Path.DirectorySeparatorChar,Path.AltDirectorySeparatorChar)[0])
            .Where(d=>d.StartsWith("AF Vanilla Fit ",StringComparison.Ordinal)&&
                (d.EndsWith("_top",StringComparison.Ordinal)||d.EndsWith("_dwn",StringComparison.Ordinal)||d.EndsWith("_glv",StringComparison.Ordinal)||d.EndsWith("_sho",StringComparison.Ordinal)))
            .ToHashSet(StringComparer.OrdinalIgnoreCase);
        if(SyncOptions(root,id,shape,preset,wornFits)) { drawing=true; return null; }
        if (tree == null || !tree.Values.Any(paths => paths.Any(p => p.StartsWith("chara/equipment/", StringComparison.Ordinal) && p.EndsWith(".mdl", StringComparison.Ordinal))))
        {
            drawing = true;
            return null;
        }
        string legacy = Path.Combine(root,"Vanilla to Aetherform " + id.ToString("N")) + Path.DirectorySeparatorChar;
        if (!migrated.Contains(id) && tree.Any(row => Path.IsPathFullyQualified(row.Key) &&
            Path.GetFullPath(row.Key).StartsWith(legacy,StringComparison.OrdinalIgnoreCase) &&
            row.Value.Any(path => Equipment.IsMatch(path) && Vanilla(id,path))))
        {
            migrated.Add(id);
            RequestRedraw();
            drawing = true;
            return null;
        }
        var materials = tree.Values.SelectMany(paths => paths)
            .Where(x => x.EndsWith(".mtrl", StringComparison.OrdinalIgnoreCase))
            .Distinct(StringComparer.OrdinalIgnoreCase).Order(StringComparer.OrdinalIgnoreCase).ToArray();
        var pieces = new Dictionary<string,Item>();
        foreach (var (actual, paths) in tree)
        foreach (var path in paths)
        {
            var m = Equipment.Match(path);
            if (!m.Success || m.Groups["set"].Value is "0000" or "9903") continue;
            customFits.Request(path);
            var slot = m.Groups["slot"].Value;
            ushort race = ushort.Parse(m.Groups["race"].Value);
            if(selection!=null&&((selection.Layout!="female"&&slot is not ("_top" or "_dwn"))||m.Groups["set"].Value=="0279"||Path.IsPathFullyQualified(actual)))continue;
            if (Path.IsPathFullyQualified(actual))
            {
                if (race is not (201 or 401 or 601 or 801 or 1001 or 1401 or 1601 or 1801)) continue;
                var relative=Path.GetRelativePath(root,actual);
                var directory=relative.Split(Path.DirectorySeparatorChar,Path.AltDirectorySeparatorChar)[0];
                if(directory.StartsWith(StandaloneRefit.Prefix,StringComparison.Ordinal))
                {
                    string manifest=Path.Combine(root,directory,"meta.json");
                    if(!File.Exists(manifest)) continue;
                    using var standalone=JsonDocument.Parse(File.ReadAllBytes(manifest));
                    var metadata=standalone.RootElement;
                    if(!metadata.TryGetProperty("Identifier",out var identifier) || identifier.GetGuid()!=StandaloneRefit.Identity(directory) ||
                        !metadata.TryGetProperty("AetherformSource",out var original)) continue;
                    string originalDirectory=original.GetString()!;
                    if(!Directory.Exists(Path.Combine(root,originalDirectory))) continue;
                    if(ProtectedOverride(directory)) continue;
                    var active=collectionSettings.GetValueOrDefault(directory).Options ?? [];
                    var sourceSettings=metadata.TryGetProperty("AetherformLayoutVersion",out _)?RefitModLayout.SourceSettings(metadata):active;
                    var input=FamilySource(root,originalDirectory,path,true,sourceSettings);
                    if(input!=null && !RefitModLayout.HasSize(metadata,RefitModLayout.SizeFromPreset(preset),shape,input.Revision,Path.Combine(root,directory)))
                        pieces[path]=new(path,path,slot,race,ClassificationStore.Unclassified,
                            input with {SourcePriority=collectionSettings.GetValueOrDefault(directory).Priority});
                    continue;
                }
                var source=FamilySource(root,directory,path);
                if(source!=null && string.Equals(source.File,actual,StringComparison.OrdinalIgnoreCase))
                    pieces[path]=new(path,path,slot,race,ClassificationStore.Unclassified,source);
                continue;
            }
            if (!targets.ContainsKey(slot) && !(selection?.Layout=="female" && slot is "_glv" or "_sho")) continue;
            if (!actual.Equals(path, StringComparison.OrdinalIgnoreCase) || !Vanilla(id, path)) continue;
            if(selection!=null&&selection.Race!=201)
            {
                if(race!=101&&race!=selection.Race&&race!=wearerRace)continue;
            }
            else if (race != 101 && race is not (201 or 401 or 601 or 801 or 1001 or 1401 or 1601 or 1801)) continue;
            string output = race == 101 ? path.Replace("/c0101e", $"/c{selection?.Race??201:D4}e") : path;
            if (output != path && !Vanilla(id, output)) continue;
            // Snapshot the equipped material variant before leaving the game thread.
            var prefix = $"chara/equipment/e{m.Groups["set"].Value}/material/";
            var worn = materials.Where(x => x.StartsWith(prefix,StringComparison.OrdinalIgnoreCase)).ToArray();
            var entry = runtime.Get(path) with
            {
                Selection=selection,
                CaptureIndexMaps = assets => RefitIndexMaps.Capture(data.GameData, worn, assets,
                    message => log.Warning("{Message}", message))
            };
            pieces[output] = new(path, output, slot, race, classifications.Get(path),CustomRevision:customCurrent.Revision([path]),Runtime:entry);
        }
        var items = pieces.Values.OrderBy(x => x.Path).ToArray();
        var key = Hash(id + "|" + root + "|" + shape + "|" + string.Join('|',items.Select(i => i.Path + i.Revision + JsonSerializer.Serialize(i.Family?.Settings) + i.Family?.SourcePriority)));
        return new(id, root, shape, targets, labels["_top"], labels["_dwn"], legs, body, preset, items, key,customCurrent,rigs,morph);
    }

    private static string Option(string preset,string shape,string slot,string revision,bool family=false) =>
        RefitModLayout.SizeFromPreset(preset);

    private Dictionary<string,string> ShapeTargets(ShapeRefit fit,bool visible=false)
    {
        var files=new[]{"_top","_dwn"}.ToDictionary(fit.Bare,s=>Path.Combine(fit.Body,(visible?"visible":"")+s+".mdl"));
        var morphed=CustomiseMorphStore.ApplyForLayout(Path.Combine(pi.GetPluginConfigDirectory(),"geometry-morphs"),files,fit.Morph,layout:fit.Layout);
        return new[]{"_top","_dwn"}.ToDictionary(s=>s,s=>morphed[fit.Bare(s)]);
    }
    private (string Shape,string Size) ShapeIdentity(ShapeRefit fit,string rig)
    {
        bool useV5=fit.Layout=="female";
        string digest=Hash(string.Join("|",useV5?"shape-v5":"shape-v4",fit.Layout,RefitContent.Body(fit.Body),fit.Morph?.Revision,fit.BindingRace,fit.BindingSource==null?"":Path.GetFileName(fit.BindingSource),rig,gameVersion,runtime.Generation));
        return (digest,RefitModLayout.ShapePreset(fit.Layout,digest,useV5));
    }
    internal (string Shape,string Size) WardrobeShape(string root,string body,Guid collection,Dictionary<string,List<string>> selected,BodyGeometryMorph? morph=null,ShapeRefit? selection=null)
    {
        if(selection!=null)return ShapeIdentity(selection,rigResources.Capture(path=>Resolved(collection,path)).Revision);
        ReadChoices(Path.Combine(root,body));
        var targets=new Dictionary<string,string>();var labels=new Dictionary<string,string>();
        foreach(var (slot,group) in Groups)
        {
            string option=selected.GetValueOrDefault(group)?.FirstOrDefault()??defaults[slot];
            if(choices[slot].TryGetValue(option,out var path))targets[slot]=path;
            if(slot is "_top" or "_dwn")labels[slot]=option;
        }
        var legs=selected.GetValueOrDefault("Leg Options")?.Order().ToArray()??[];
        if(morph!=null)targets=CustomiseMorphStore.Apply(Path.Combine(pi.GetPluginConfigDirectory(),"geometry-morphs"),targets,morph);
        var rig=rigResources.Capture(path=>Resolved(collection,path));
        string shape=Hash("Vanilla/Aetherform/native-skin-v2|"+rig.Revision+"|"+gameVersion+"|"+string.Join('|',legs)+"|"+
            RefitContent.Targets(targets));
        string preset=string.Join(" / ",new[]{labels.GetValueOrDefault("_top",""),labels.GetValueOrDefault("_dwn","")}.Concat(legs));
        return(shape,RefitModLayout.SizeFromPreset(preset));
    }

    private readonly Dictionary<string,(string Size,LayerOptions.Equipment Layer,bool Alternate)> layerFits=new(StringComparer.OrdinalIgnoreCase);
    private string lastPair="",activeClearance="";
    internal Func<Guid,string,string,bool?>? WardrobeLayer { get; init; }
    internal void RefreshLayers()=>synced="";

    // Size synchronization loads the profiles once. Swapping lower garments
    // subsequently only compares the two worn profiles and switches a setting.
    private bool SelectLayers(Guid collection,HashSet<string>? worn,bool refresh=false)
    {
        string next="";
        if(worn!=null)
        {
            var bottom=worn.FirstOrDefault(d=>d.EndsWith("_dwn",StringComparison.Ordinal)&&layerFits.ContainsKey(d)&&!ProtectedOverride(d));
            if(bottom!=null)
                next=worn.FirstOrDefault(d=>layerFits.TryGetValue(d,out var top)&&top.Alternate&&
                    top.Layer.NeedsClearance(layerFits[bottom].Layer))??"";
        }
        bool changed=false;
        if(refresh||activeClearance!=next)
            foreach(var (dir,fit) in layerFits)
                if(fit.Alternate&&(refresh||dir==activeClearance||dir==next))
                {
                    var selected=fit.Size+(dir==next?LayerOptions.Suffix:"");
                    changed|=WardrobeLayer?.Invoke(collection,dir,selected)??ApplySettings(collection,dir,selected);
                }
        activeClearance=next;
        return changed;
    }

    private bool SyncOptions(string root,Guid collection,string? shape,string? preset,HashSet<string>? worn=null)
    {
        string key=root+"|"+collection+"|"+shape+"|"+priority+"|"+classifications.Generation+"|"+runtime.Generation;
        bool changed=false;
        var mods=pi.GetIpcSubscriber<Dictionary<string,string>>("Penumbra.GetModList").InvokeFunc();
        // A busy model only defers organisation. Retry even if the selected
        // size and the collection key below have not changed.
        foreach(var directory in placements.Due(root,mods,Environment.TickCount64))
            PlaceRefit(root,directory,"vanilla");
        foreach(string directory in mods.Keys.Where(d=>d.StartsWith(StandaloneRefit.Prefix,StringComparison.Ordinal) ||
            d.StartsWith("AF Family Fit ",StringComparison.Ordinal)))
        {
            string file=Path.Combine(root,directory,"meta.json");
            if(!File.Exists(file)) continue;
            using var metadata=JsonDocument.Parse(File.ReadAllBytes(file));
            if(metadata.RootElement.TryGetProperty("Identifier",out var identifier) && identifier.GetGuid()==StandaloneRefit.Identity(directory) &&
                (metadata.RootElement.TryGetProperty("AetherformSource",out _) || metadata.RootElement.TryGetProperty("FamilySourceDirectory",out _)))
                PlaceFamilyMod(root,directory);
        }
        var familyStates=new Dictionary<string,FamilyRefit.Input?>();
        foreach(var dir in mods.Keys.Where(s=>s.StartsWith("AF Family Fit ",StringComparison.Ordinal)))
        {
            string file=Path.Combine(root,dir,"meta.json");
            if(!File.Exists(file)) continue;
            using var meta=JsonDocument.Parse(File.ReadAllBytes(file));
            var identity=new Guid(SHA256.HashData(Encoding.UTF8.GetBytes(dir)).AsSpan(0,16));
            if(!meta.RootElement.TryGetProperty("Identifier",out var identifier) || identifier.GetGuid()!=identity ||
                !meta.RootElement.TryGetProperty("FamilySourceDirectory",out _) || !meta.RootElement.TryGetProperty("FamilyGamePath",out _)) continue;
            var sourceDirectory=meta.RootElement.GetProperty("FamilySourceDirectory").GetString()!;
            var gamePath=meta.RootElement.GetProperty("FamilyGamePath").GetString()!;
            var winner=shape==null ? null : WinningFamilySource(root,gamePath);
            familyStates[dir]=winner!=null && string.Equals(Path.GetFileName(winner.Directory),sourceDirectory,StringComparison.OrdinalIgnoreCase) ? winner : null;
            key+="|"+dir+familyStates[dir]?.Revision;
        }
        // A newly enabled source refit also supersedes a cached vanilla output.
        key+="|"+Hash(string.Join('|',collectionSettings.Where(p=>p.Value.Enabled &&
            (!GeneratedFit(p.Key) || p.Key.StartsWith(StandaloneRefit.Prefix,StringComparison.Ordinal)))
            .OrderBy(p=>p.Key).Select(p=>p.Key+p.Value.Priority+JsonSerializer.Serialize(p.Value.Options))));
        key+="|custom:"+customCurrent.CatalogRevision;
        key+="|disabled:"+string.Join("|",mods.Keys.Where(d=>d.StartsWith("AF Vanilla Fit ",StringComparison.Ordinal)&&
            !collectionSettings.GetValueOrDefault(d).Enabled).Order());
        string pairKey=worn==null?"":string.Join('|',worn.Order());
        if(key==synced)
        {
            if(lastPair==pairKey)return false;
            changed=SelectLayers(collection,worn);
            lastPair=pairKey;
            if(changed)RequestRedraw();
            return changed;
        }
        layerFits.Clear();
        foreach(string directory in mods.Keys.Where(d=>d.StartsWith(StandaloneRefit.Prefix,StringComparison.Ordinal)))
            changed|=SyncStandaloneSize(root,collection,directory,shape,preset);
        foreach(var dir in mods.Keys.Where(s=>s.StartsWith("AF Vanilla Fit ",StringComparison.Ordinal) || familyStates.ContainsKey(s)))
        {
            var file=Path.Combine(root,dir,"meta.json");
            if(!File.Exists(file)) continue;
            using var doc=JsonDocument.Parse(File.ReadAllBytes(file));
            var meta=doc.RootElement;
            var identity=new Guid(SHA256.HashData(Encoding.UTF8.GetBytes(dir)).AsSpan(0,16));
            if(!meta.TryGetProperty("Identifier",out var identifier) || identifier.GetGuid()!=identity) continue;
            if(dir.StartsWith("AF Vanilla Fit ",StringComparison.Ordinal))PlaceRefit(root,dir,"vanilla");
            string? selected=null;
            int fitPriority=priority;
            if(shape!=null && meta.TryGetProperty("Groups",out var groups))
            {
                bool family=familyStates.TryGetValue(dir,out var source);
                string revision=family ? source?.Revision ?? "unavailable" : VanillaRevision(dir["AF Vanilla Fit ".Length..]);
                string option=Option(preset!,shape,dir[^4..],revision,family);
                if(source!=null) fitPriority=FamilyPriority(source);
                if(family) option=""; // Migrate legacy model-only overlays to standalone exports.
                if(!family)
                {
                    var stem=dir["AF Vanilla Fit ".Length..];
                    string gamePath=$"chara/equipment/e{stem.Substring(6,4)}/model/{stem}.mdl";
                    if(WinningFamilySource(root,gamePath)!=null || StandaloneSupplies(root,gamePath)) option="";
                }
                foreach (var group in groups.EnumerateArray())
                {
                    if (group.GetProperty("Name").GetString() != RefitModLayout.Sizes || !RefitModLayout.HasSize(meta,option,shape,revision)) continue;
                    foreach (var candidate in group.GetProperty("Options").EnumerateArray())
                    {
                        if (candidate.GetProperty("Name").GetString() != option ||
                            !candidate.TryGetProperty("Files",out var files)) continue;
                        var paths=files.EnumerateObject().Select(f=>Path.Combine(root,dir,f.Value.GetString()!)).ToArray();
                        if (paths.Length>0 && paths.All(File.Exists)) selected=option;
                    }
                    break;
                }
            }
            if(selected!=null&&shape!=null&&!ProtectedOverride(dir)&&dir.StartsWith("AF Vanilla Fit ",StringComparison.Ordinal))
            {
                var folder=Path.Combine(root,dir);
                var node=JsonNode.Parse(meta.GetRawText())!.AsObject();
                if(LayerOptions.ForEquipment(node,selected,shape,folder) is {} profile)
                {
                    bool alternate=dir.EndsWith("_top",StringComparison.Ordinal)&&LayerOptions.HasAlternate(node,selected,shape,folder);
                    layerFits[dir]=(selected,profile,alternate);
                    if(alternate)continue;
                }
            }
            if(!familyStates.ContainsKey(dir)&&!ProtectedOverride(dir)&&
                meta.TryGetProperty("AetherformLayoutVersion",out var version)&&version.GetInt32()==RefitModLayout.Version)
            {
                // A missing size must be a no-op, never the last worn body.
                var manifest=JsonNode.Parse(meta.GetRawText())!.AsObject();
                if(RefitModLayout.EnsureEmptySize(manifest))
                {
                    ManagedBody.Write(file,manifest);
                    PenumbraReload.Run(pi,dir);
                }
                selected??=RefitModLayout.NoFit;
            }
            changed |= ApplySettings(collection,dir,selected,fitPriority);
        }
        changed|=SelectLayers(collection,worn,true);
        lastPair=pairKey;
        synced=key;
        if(changed) RequestRedraw();
        return changed;
    }

    private bool SyncStandaloneSize(string root,Guid collection,string directory,string? shape,string? preset)
    {
        if(ProtectedOverride(directory))return false;
        string file=Path.Combine(root,directory,"meta.json");if(!File.Exists(file))return false;
        using var doc=JsonDocument.Parse(File.ReadAllBytes(file));var meta=doc.RootElement;
        if(!meta.TryGetProperty("AetherformLayoutVersion",out var layout)||layout.GetInt32()!=RefitModLayout.Version||
            !meta.TryGetProperty("Identifier",out var identifier)||identifier.GetGuid()!=StandaloneRefit.Identity(directory)||
            !meta.TryGetProperty("AetherformRefittedGamePaths",out var paths))return false;
        string original=meta.GetProperty("AetherformSource").GetString()!;
        var path=paths.EnumerateArray().Select(p=>p.GetString()!).FirstOrDefault();if(path==null)return false;
        var manifest=JsonNode.Parse(meta.GetRawText())!.AsObject();
        if(RefitModLayout.EnsureEmptySize(manifest))
        {
            ManagedBody.Write(file,manifest);
            PenumbraReload.Run(pi,directory);
        }
        string size=RefitModLayout.NoFit;
        if(shape!=null&&preset!=null)
        {
            var source=FamilySource(root,original,path,true,RefitModLayout.SourceSettings(meta));
            var candidate=RefitModLayout.SizeFromPreset(preset);
            if(source!=null&&RefitModLayout.HasSize(meta,candidate,shape,source.Revision,Path.Combine(root,directory)))
                size=candidate;
        }
        return ApplySettings(collection,directory,size,collectionSettings.TryGetValue(directory,out var current)?current.Priority:priority);
    }

    private int FamilyPriority(FamilyRefit.Input source)
    {
        int sourcePriority=collectionSettings.GetValueOrDefault(Path.GetFileName(source.Directory)).Priority;
        return Math.Max(priority,sourcePriority==int.MaxValue ? int.MaxValue : sourcePriority+1);
    }

    private bool StandaloneSupplies(string root,string gamePath)
    {
        foreach(var (directory,settings) in collectionSettings.Where(p=>p.Value.Enabled && p.Key.StartsWith(StandaloneRefit.Prefix,StringComparison.Ordinal)))
        {
            if(!resolvedSources.TryGetValue(directory,out var files))
                resolvedSources[directory]=files=FamilyRefit.ResolveFiles(Path.Combine(root,directory),settings.Options);
            if(files.ContainsKey(gamePath)) return true;
        }
        return false;
    }

    // Disk and Penumbra can disagree after an option is appended. Retry the
    // current selection on a later capture, never replay an old outfit.
    private readonly Dictionary<(Guid Collection,string Dir,string Option),(int Attempts,long Due)> missingSizes=[];
    private void RetryMissingSizes(long now)
    {
        foreach(var key in missingSizes.Where(p=>p.Value.Due<=now).Select(p=>p.Key).ToArray())
        {
            missingSizes[key]=(missingSizes[key].Attempts,long.MaxValue);
            synced="";
        }
    }

    private bool SelectSize(Guid collection,string dir,string option)
    {
        var key=(collection,dir,option);
        var (attempts,due)=missingSizes.GetValueOrDefault(key);
        if(due!=long.MaxValue&&due>Environment.TickCount64)return false;
        var set=pi.GetIpcSubscriber<Guid,string,string,string,string,int>("Penumbra.TrySetModSetting.V5");
        int Select()=>set.InvokeFunc(collection,dir,"",RefitModLayout.Sizes,option);
        int result=Select();
        if(result is 4 or 5) // OptionGroupMissing / OptionMissing
        {
            var read=pi.GetIpcSubscriber<string,string,IReadOnlyDictionary<string,(string[],int)>?>("Penumbra.GetAvailableModSettings.V5");
            bool Loaded()=>read.InvokeFunc(dir,"")?.TryGetValue(RefitModLayout.Sizes,out var group)==true&&group.Item1.Contains(option);
            bool loaded=Loaded();
            bool published=false;
            if(!loaded&&attempts==0&&GeneratedFit(dir)&&Path.GetFileName(dir)==dir)
            {
                var root=pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc();
                var path=Path.Combine(root,dir,"meta.json");
                if(File.Exists(path))
                {
                    using var doc=JsonDocument.Parse(File.ReadAllBytes(path));
                    var meta=doc.RootElement;
                    published=meta.TryGetProperty("Identifier",out var id)&&id.TryGetGuid(out var owner)&&owner==StandaloneRefit.Identity(dir)&&
                        meta.TryGetProperty("Groups",out var groups)&&groups.EnumerateArray().Any(g=>
                            g.GetProperty("Name").GetString()==RefitModLayout.Sizes&&g.GetProperty("Options").EnumerateArray()
                                .Any(o=>o.GetProperty("Name").GetString()==option));
                }
                if(published)
                {
                    PenumbraReload.Run(pi,dir);
                    loaded=Loaded();
                }
            }
            if(loaded)result=Select();
            if(result is 4 or 5)
            {
                if(attempts<3)
                {
                    missingSizes[key]=(attempts+1,Environment.TickCount64+(2000L<<attempts));
                    log.Warning("Penumbra rejected {Dir} / Sizes / {Option} (code {Code}, loaded {Loaded}, reloaded {Reloaded}). Retry {Attempt}/3 scheduled.",
                        dir,option,result,loaded,published,attempts+1);
                }
                else if(attempts==3)
                {
                    missingSizes[key]=(4,long.MaxValue);
                    log.Warning("Penumbra still lacks {Dir} / Sizes / {Option} (code {Code}). Leaving this refit unchanged.",dir,option,result);
                }
                return false;
            }
            if(result is 0 or 1)log.Information("Recovered Penumbra refit option {Dir} / Sizes / {Option} (reloaded {Reloaded}).",dir,option,published);
        }
        if(result is not (0 or 1))throw new InvalidOperationException($"Penumbra could not select {dir} / Sizes / {option} (code {result}).");
        missingSizes.Remove(key);
        return true;
    }

    private bool ApplySettings(Guid collection,string dir,string? option,int? requestedPriority=null)
    {
        int fitPriority=requestedPriority ?? priority;
        if(ProtectedOverride(dir)) return false;
        var (code,current)=pi.GetIpcSubscriber<Guid,string,string,bool,bool,int,
            (int,(bool,int,Dictionary<string,List<string>>,bool,bool)?)>("Penumbra.GetCurrentModSettingsWithTemp").InvokeFunc(collection,dir,"",false,true,0);
        Ok(code);
        bool changed=false;
        if(option!=null)
        {
            if(current?.Item3.GetValueOrDefault(RefitModLayout.Sizes)?.FirstOrDefault()!=option)
            {
                if(!SelectSize(collection,dir,option))return false;
                changed=true;
            }
            if(current?.Item2!=fitPriority)
            { Ok(pi.GetIpcSubscriber<Guid,string,string,int,int>("Penumbra.TrySetModPriority.V5").InvokeFunc(collection,dir,"",fitPriority)); changed=true; }
        }
        if((current?.Item1??false)!=(option!=null))
        { Ok(pi.GetIpcSubscriber<Guid,string,string,bool,int>("Penumbra.TrySetMod.V5").InvokeFunc(collection,dir,"",option!=null)); changed=true; }
        if(changed&&AppearanceTrace.Enabled)AppearanceTrace.Record("refit-settings",()=>new {
            collection=AppearanceTrace.Digest(collection.ToString()),mod=AppearanceTrace.Digest(dir),
            optionKey=AppearanceTrace.Digest(option),enabled=option!=null,fitPriority});
        return changed;
    }

    private bool ProtectedOverride(string directory) =>
        RefitOverride.Protected(collectionSettings.TryGetValue(directory,out var settings),settings.Priority,priority);

    private bool Vanilla(Guid id, string path) => string.Equals(Resolved(id,path),path,StringComparison.OrdinalIgnoreCase);

    private FamilyRefit.Input? FamilySource(string root,string directory,string gamePath,bool allowDisabled=false,Dictionary<string,List<string>>? selectedOptions=null)
    {
        var key=(directory,gamePath);
        if(!allowDisabled && familySources.TryGetValue(key,out var cached)) return cached;
        FamilyRefit.Input? source=null;
        if(!GeneratedFit(directory) &&
            installed.TryGetValue(directory,out var name) &&
            collectionSettings.TryGetValue(directory,out var setting) && (setting.Enabled || allowDisabled))
        {
            string folder=Path.Combine(root,directory);
            if(!Directory.Exists(folder)) {familySources[key]=null;return null;}
            if(selectedOptions!=null || !resolvedSources.TryGetValue(directory,out _))
            {
                resolvedSources[directory]=FamilyRefit.ResolveFiles(folder,CustomFitOptions.NormalizeKnown(selectedOptions ?? setting.Options,customCurrent));
            }
            var file=resolvedSources[directory].GetValueOrDefault(gamePath);
            if(file!=null && File.Exists(file))
            {
                var bodies=installed.Where(p=>FamilyRefit.IsBody(p.Value)).Select(p=>Path.Combine(root,p.Key))
                    .Concat(FamilyRefit.KnownBodyDirectories(root).Where(p=>installed.ContainsKey(Path.GetFileName(p))))
                    .Distinct(StringComparer.OrdinalIgnoreCase).Order().ToArray();
                var settings=(selectedOptions ?? setting.Options).ToDictionary(p=>p.Key,p=>p.Value.ToList());
                var input=new FamilyRefit.Input(folder,file,"",settings,bodies)
                {
                    Installed=installed.ToDictionary(),FamilyHint=FamilyRefit.IsGear(name),SourcePriority=setting.Priority
                };
                sourceBodyRevision ??= FamilyRefit.BodyRevision(bodies);
                if(!sourceRevisions.TryGetValue(folder,out var sourceStamp) || Environment.TickCount64-sourceStamp.Checked>=1000)
                    sourceRevisions[folder]=sourceStamp=(Environment.TickCount64,StandaloneRefit.Revision(folder));
                var paths=StandaloneRefit.GamePaths(folder);
                foreach(var path in paths) customFits.Request(path);
                string customRevision=customCurrent.Revision(paths);
                string revision=Hash("standalone-standard-layout-v2|"+sourceBodyRevision+"|"+sourceStamp.Revision+(customRevision.Length==0?"":"|custom:"+customRevision));
                source=input with {Revision=revision};
            }
        }
        familySources[key]=source;
        return source;
    }

    private FamilyRefit.Input? WinningFamilySource(string root,string gamePath)
    {
        if(winningFamilySources.TryGetValue(gamePath,out var cached)) return cached;
        var source=collectionSettings.Where(p=>p.Value.Enabled && !GeneratedFit(p.Key))
            .OrderByDescending(p=>p.Value.Priority).ThenBy(p=>p.Key,StringComparer.OrdinalIgnoreCase)
            .Select(p=>FamilySource(root,p.Key,gamePath)).FirstOrDefault(p=>p!=null);
        winningFamilySources[gamePath]=source;
        return source;
    }

    private string Resolved(Guid id, string path)
    {
        var (code, actual) = pi.GetIpcSubscriber<Guid,string,(int,string?)>("Penumbra.ResolvePath").InvokeFunc(id, path);
        return code == 0 ? actual ?? "" : "";
    }

    private static string[] Required(string slot) => slot switch
    {
        "_glv" => ["_glv", "_top", "_dwn"], "_sho" => ["_sho", "_dwn", "_top"],
        "_dwn" => ["_dwn", "_top"], _ => ["_top", "_dwn"],
    };

    private Batch Generate(Snapshot request, CancellationToken token)
    {
        long attemptGeneration=failures.Generation;
        names ??= GarmentFit.ItemLookup(data,log);
        var fits = new List<Fit>();
        var errors = new List<(string,string)>();
        var exports = new List<Export>();
        Directory.CreateDirectory(cache);
        Directory.CreateDirectory(familyCache);
        var families = FamilyQueue(request);
        queue.Set(families.Select(g => new RefitQueue.Entry(g.Key, Path.GetFileName(g.Key)))
            .Concat(request.Items.Where(i => i.Family == null).Select(i => new RefitQueue.Entry(i.Path, ItemLabel(i)))));
        foreach(var group in families)
        {
            token.ThrowIfCancellationRequested();
            var family=group.First().Family!;
            int modelNumber = 0, totalModels = ModelCost(group.Key);
            queue.Start(group.Key, "Preparing option variants");
            string directory=StandaloneRefit.DirectoryName(family.Directory,request.Shape,family.Revision);
            string destination=Path.Combine(request.Root,directory);
            try
            {
                var resolvedFits=new Dictionary<string,FamilyRefit.Result>();
                var variants=new CustomFitOptions();
                StandaloneRefit.Build(family.Directory,destination,request.Shape,family.Revision,family.Settings,model=>
                {
                    token.ThrowIfCancellationRequested();
                    queue.Detail($"Model {++modelNumber} of {(totalModels == int.MaxValue ? "unknown" : totalModels)}: {Path.GetFileNameWithoutExtension(model.GamePath)}");
                    var custom=variants.For(model);
                    var input=family with {File=model.File,Settings=CustomFitOptions.NormalizeKnown(model.Settings,request.Custom),
                        PinSource=custom!=null,PreparationKey=custom==null?"":custom.Bundle.Revision+custom.Variant.Id,
                        Prepare=request.Custom.Revision([model.GamePath]).Length==0?null:bytes=>request.Custom.Prepare(model.GamePath,"family",bytes,custom?.Bundle,custom?.Variant)};
                    string key=Hash("standalone-model-v1|"+request.Shape+family.Revision+model.GamePath+RefitContent.Digest(model.File)+JsonSerializer.Serialize(model.Settings.OrderBy(p=>p.Key,StringComparer.Ordinal)));
                    string output=Path.Combine(familyCache,key+".mdl");
                    if(File.Exists(output)) return File.ReadAllBytes(output);
                    string rig=model.Race.ToString("D4");
                    FamilyRefit.Result Generate(FamilyRefit.Input candidate)=>FamilyRefit.GenerateCached(candidate,model.GamePath,model.Slot,request.Targets,request.LegOptions,log,token,model.Race,
                        model.Race==201 ? null : request.Rig.Read("chara/xls/boneDeformer/human.pbd",Game),
                        model.Race==201 ? null : request.Rig.Read($"chara/human/c{rig}/skeleton/base/b0001/skl_c{rig}b0001.sklb",Game),resolvedFits);
                    FamilyRefit.Result fit;
                    try {fit=Generate(input);}
                    catch(Exception ex) when(ex is not OperationCanceledException && custom==null && input.Prepare!=null)
                    {
                        log.Warning("[Aetherform] Custom reference declined for {Path}; using the automatic fit: {Reason}",model.GamePath,ex.GetBaseException().Message);
                        fit=Generate(input with {Prepare=null,PreparationKey="automatic-fallback"});
                    }
                    token.ThrowIfCancellationRequested();
                    Write(output,fit.Model);
                    log.Information("[Aetherform] Standalone {Path}: {Option}",model.GamePath,fit.Option);
                    return fit.Model;
                },token,meta=>variants.Append(meta,family.Directory,request.Custom),RefitModLayout.SizeFromPreset(request.Preset));
                exports.Add(new(directory,family,family.SourcePriority));
                // Activate this complete mod on the main thread now. The next
                // snapshot excludes it and starts the remaining source mods,
                // so a large unrelated export cannot hold completed fits back.
                return new(request,fits,exports,errors);
            }
            catch(Exception ex) when(ex is not OperationCanceledException)
            { errors.Add((Path.GetFileName(family.Directory),ex.GetBaseException().Message)); }
        }
        foreach (var item in request.Items.Where(i=>i.Family==null))
        {
            queue.Start(item.Path);
            token.ThrowIfCancellationRequested();
            var key = Hash((item.Slot switch { "_top" => "motion-top-v5|", "_dwn" => "motion-bottom-v5|", "_glv" => "skin-contact-glove-v4|", "_sho" => "skin-contact-shoe-v1|", _ => "" }) + request.Shape + item.Path + "|native-skin-v2|af-extremities-v1|" + item.Revision);
            var output = Path.Combine(cache,key + ".mdl");
            try
            {
                if (!File.Exists(output))
                {
                    if (failures.Contains(key)) { errors.Add((item.Path, "Previously declined for this shape. Retry declined fits is available in the refit queue.")); continue; }
                    var result=SolveVanilla(request,item,token,layerCache:output);
                    token.ThrowIfCancellationRequested();
                    Write(output,result);
                }
                var variants=new List<VariantFit>();
                var bundle=item.Runtime?.Selection!=null||item.CustomRevision.Length==0?null:request.Custom.Match(item.Path,"vanilla",Game(item.Path));
                if(bundle!=null) foreach(var variant in bundle.Recipe.Variants)
                {
                    queue.Detail("Option: " + variant.Name);
                    string variantOutput=Path.Combine(cache,Hash(key+"|"+bundle.Revision+"|"+variant.Id)+".mdl");
                    try
                    {
                        if(!File.Exists(variantOutput)) Write(variantOutput,SolveVanilla(request,item,token,bundle,variant));
                        variants.Add(new(bundle.Recipe.Id+"/"+variant.Id,variant.Name,variantOutput));
                    }
                    catch(Exception ex) when(ex is not OperationCanceledException) {errors.Add((item.Path+" / "+variant.Name,ex.GetBaseException().Message));}
                }
                fits.Add(new(item, output,variants));
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                token.ThrowIfCancellationRequested();
                if (ex is InvalidDataException) failures.Add(key,attemptGeneration);
                errors.Add((item.Path, ex.GetBaseException().Message));
            }
        }
        return new(request,fits,exports,errors);
    }

    // Native item/IMC facts apply to every equipment set, including unseen gear.
    private object[] NativeVisibilityStates(string path,string slot)
    {
        var match=Equipment.Match(path);if(!match.Success)return [];
        ushort set=ushort.Parse(match.Groups["set"].Value);
        byte[]? imc=data.GetFile($"chara/equipment/e{set:D4}/e{set:D4}.imc")?.Data;
        if(imc==null)return []; // Retain every contact when native evidence is absent.
        int part=slot switch{"_top"=>1,"_glv"=>2,"_dwn"=>3,"_sho"=>4,_=>-1};
        if(imc.Length<4)throw new InvalidDataException("Truncated native IMC table");
        int count=BitConverter.ToUInt16(imc,0),mask=BitConverter.ToUInt16(imc,2);
        int[] parts=Enumerable.Range(0,16).Where(i=>(mask&(1<<i))!=0).ToArray();
        int column=Array.IndexOf(parts,part);if(column<0)return [];
        if(imc.Length!=4+6*(count+1)*parts.Length)throw new InvalidDataException("Invalid native IMC table length");
        var variants=new HashSet<int>();
        foreach(var item in data.GetExcelSheet<Lumina.Excel.Sheets.Item>())
        {
            ulong model=item.ModelMain;if((ushort)model!=set)continue;
            var equip=item.EquipSlotCategory.Value;
            bool same=slot switch{"_top"=>equip.Body!=0,"_dwn"=>equip.Legs!=0,"_glv"=>equip.Gloves!=0,"_sho"=>equip.Feet!=0,_=>false};
            if(same)variants.Add((byte)(model>>16));
        }
        return variants.Where(v=>v<=count).Order().Select(v=>
        {
            int at=4+6*(v*parts.Length+column);
            return (object)new{variant=v,variantMask=BitConverter.ToUInt16(imc,at+2)&1023};
        }).ToArray();
    }

    private byte[] Game(string path) => data.GetFile(path)?.Data ?? throw new FileNotFoundException(path);
    private byte[] SolveVanilla(Snapshot request,Item item,CancellationToken token,CustomFitBundle? chosen=null,CustomFitVariant? variant=null,string? layerCache=null)
    {
        token.ThrowIfCancellationRequested();
        var selected=new Dictionary<string,string>();var originals=new Dictionary<string,string>();
        if(item.Runtime?.Selection is {} selection)
        {
            byte[] ReadRig(string path)=>request.Rig.Read(path,Game);
            byte[]? pbd=null;
            if(selection.Race==301||item.Race!=selection.Race)pbd=ReadRig("chara/xls/boneDeformer/human.pbd");
            byte[] Skeleton(ushort code)=>ReadRig($"chara/human/c{code:D4}/skeleton/base/b0001/skl_c{code:D4}b0001.sklb");
            foreach(string slot in new[]{"_top","_dwn","_glv","_sho"})
            {
                // Match the provenance of the inherited skin, including the upper
                // when a Highlander wears a c0101 garment.
                bool inherited=selection.Race==301&&(slot!="_top"||item.Race==101);
                var file=Path.Combine(cache,Hash(gameVersion+request.Rig.Revision+selection.Bare(slot)+inherited)+".mdl");
                if(!File.Exists(file))
                {
                    var model=inherited
                        ?selection.ConvertRace(Game(VanillaToAetherform.Bare(slot,101)),101,pbd,Skeleton(301))
                        :Game(selection.Bare(slot));
                    Write(file,model);
                }
                originals[slot]=file;
            }
            if(selection.BindingSource!=null && selection.BindingRace!=201)
                selection=selection with{BindingDeformer=pbd??ReadRig("chara/xls/boneDeformer/human.pbd")};
            var worker=item.Runtime with{Selection=selection,ReadGame=Game};
            if(layerCache!=null)worker=worker with {SaveLayers=(profile,alternate)=>
            {
                if(alternate!=null)Write(layerCache+".clearance.mdl",alternate);
                Write(layerCache+".profile",Encoding.ASCII.GetBytes(profile));
            }};
            var vanilla=Game(item.Path);
            if(selection.Layout=="female" && item.Race==selection.Race && item.Slot=="_dwn" &&
               item.CustomRevision.Length!=0 && request.Custom.Match(item.Path,"vanilla",vanilla) is {} authored)
                worker=worker with{Selection=selection with{AnchorBundle=authored}};
            if(selection.Race==301&&item.Race==101)
                worker=worker with{Selection=selection with{RegistrationBody=Game(VanillaToAetherform.Bare(item.Slot,101))}};
            return runtime.Generate(worker,item.Path,vanilla,item.Slot,item.Race,originals,request.Targets,[],
                pbd,item.Race==selection.Race?null:Skeleton(item.Race==101?selection.Race:item.Race),
                Path.Combine(cache,"bindings"),null,log,selection.Layout,selection.Layout,token);
        }
        // Clearance must include the selected hands under cuffs and feet under hems.
        foreach(var slot in Required(item.Slot).Union(new[] { "_glv", "_sho" }.Where(request.Targets.ContainsKey)))
        {
            string file=Path.Combine(cache,Hash(gameVersion+Bare(slot))+".mdl");
            if(!File.Exists(file)) Write(file,Game(Bare(slot)));
            originals[slot]=file;selected[slot]=request.Targets.GetValueOrDefault(slot)??file;
        }
        var source=Game(item.Path);var bundle=chosen??request.Custom.Match(item.Path,"vanilla",source);
        string rig=item.Race==101?"0201":item.Race.ToString("D4");
        byte[] Solve(byte[] prepared,GarmentClassification? classification)=>runtime.Generate(item.Runtime,item.Path,prepared,item.Slot,item.Race,originals,selected,request.LegOptions,
            item.Race==201?null:request.Rig.Read("chara/xls/boneDeformer/human.pbd",Game),
            item.Race==201?null:request.Rig.Read($"chara/human/c{rig}/skeleton/base/b0001/skl_c{rig}b0001.sklb",Game),
            Path.Combine(cache,"bindings"),classification,log,request.ChestOption,request.LegOption,token);
        byte[] result;
        try
        {
            var baked=request.Custom.Baked(item.Path,"vanilla",source,selected,request.ChestOption,request.LegOption,request.LegOptions,bundle,variant);
            if(baked!=null) {token.ThrowIfCancellationRequested();return baked;}
            byte[] prepared=request.Custom.Prepare(item.Path,"vanilla",source,bundle,variant);
            var edit=variant??bundle?.Recipe.Default;
            var classification=edit?.Classification is {} c ? GarmentClassification.Read(bundle!.Asset(c),Path.GetFileNameWithoutExtension(item.Path)):item.Classification.Data;
            result=Solve(prepared,classification);
        }
        catch(Exception ex) when(ex is not OperationCanceledException && variant==null && bundle?.Recipe.Default!=null)
        {
            log.Warning("[Aetherform] Custom reference declined for {Path}; using the automatic fit: {Reason}",item.Path,ex.GetBaseException().Message);
            result=Solve(source,item.Classification.Data);
        }
        token.ThrowIfCancellationRequested();return result;
    }
    private static void Write(string path, byte[] bytes)
    {
        // Reuse identical files even while Penumbra/sync readers hold them open.
        // Changed files use atomic replacement and bounded sharing-lock retries.
        Aether.IO.AtomicFile.WriteAllBytes(path,bytes);
    }

    private void Install(Batch batch,bool background=false)
    {
        var snapshot = batch.Inputs;
        if (batch.Fits.Count == 0 && batch.Exports.Count == 0)
        {
            if(background)return;
            committed = snapshot.Key;
            Status = batch.Errors.FirstOrDefault().Reason ?? "No refit is needed for this gear.";
            return;
        }
        var mods = pi.GetIpcSubscriber<Dictionary<string,string>>("Penumbra.GetModList").InvokeFunc();
        foreach(var export in batch.Exports)
            try { InstallStandalone(snapshot,export,mods); }
            catch(Exception ex) { batch.Errors.Add((export.Directory,"Could not activate standalone mod: "+ex.GetBaseException().Message)); }
        foreach (var fit in batch.Fits)
        {
            var item = fit.Item;
            var stem = Path.GetFileNameWithoutExtension(item.Path);
            string dir = "AF Vanilla Fit " + stem;
            if(ProtectedOverride(dir)) continue;
            string folder = Path.Combine(snapshot.Root,dir);
            int category = item.Slot switch { "_top" => 4, "_glv" => 5, "_dwn" => 7, "_sho" => 8, _ => 0 };
            var label = names?.Invoke(category,int.Parse(Equipment.Match(item.Path).Groups["set"].Value)) ?? stem;
            string name = label + " — Aetherform";
            var identity = new Guid(SHA256.HashData(Encoding.UTF8.GetBytes(dir)).AsSpan(0,16));
            string meta = Path.Combine(folder,"meta.json");
            if (!Directory.Exists(folder))
            {
                Directory.CreateDirectory(folder);
                Write(meta, JsonSerializer.SerializeToUtf8Bytes(new { FileVersion = 4, Identifier = identity,
                    Name = name, Author = "Aetherform", Version = "1", Description = "Editable automatic refit for " + stem,
                    VanillaGamePath=item.Path }));
            }
            using (var prior = JsonDocument.Parse(File.ReadAllBytes(meta)))
                if (prior.RootElement.GetProperty("Identifier").GetGuid() != identity)
                    throw new IOException("The refit directory belongs to another mod: " + dir);
            string option=Option(snapshot.Preset,snapshot.Shape,item.Slot,item.Revision,item.Family!=null);
            string bodyFolder = Path.Combine(snapshot.Root,snapshot.BodyDirectory);
            var targets = Required(item.Slot).Where(snapshot.Targets.ContainsKey)
                .ToDictionary(k => k,k => Path.GetRelativePath(bodyFolder,snapshot.Targets[k]));
            // If the user edited a previously published 0.4.0.1 model, migrate those bytes.
            string legacy = Path.Combine(snapshot.Root,"Vanilla to Aetherform " + snapshot.Collection.ToString("N"),
                "models",Path.GetFileName(fit.Model));
            bool added = RefitModLayout.SaveVanilla(folder,item.Output,item.Path,item.Slot,snapshot.BodyDirectory,
                option,snapshot.Preset,targets,!background && File.Exists(legacy) ? legacy : fit.Model,snapshot.Shape,item.Revision);
            added|=RefitModLayout.SaveCustom(folder,item.Output,(fit.Variants??[]).Select(v=>new CustomFitOptions.VanillaVariant(v.Id,v.Name,v.Model)).ToArray());
            var morphMeta=JsonNode.Parse(File.ReadAllBytes(meta))!.AsObject();
            var morphOption=RefitModLayout.SizeGroup(morphMeta)["Options"]!.AsArray().OfType<JsonObject>().Single(o=>o["Name"]?.GetValue<string>()==option);
            string priorMorph=morphOption["AetherformGeometryMorph"]?.ToJsonString()??"null";
            morphOption["AetherformGeometryMorph"]=snapshot.Morph==null?null:JsonSerializer.SerializeToNode(snapshot.Morph);
            bool layersChanged=(background||!File.Exists(legacy))&&LayerOptions.Publish(morphMeta,morphOption,folder,item.Output,fit.Model);
            if(RefitModLayout.EnsureEmptySize(morphMeta)||layersChanged||priorMorph!=(morphOption["AetherformGeometryMorph"]?.ToJsonString()??"null")){ManagedBody.Write(meta,morphMeta);added=true;}
            if (!mods.ContainsKey(dir))
            {
                Ok(pi.GetIpcSubscriber<string,int>("Penumbra.AddMod.V5").InvokeFunc(dir));
            }
            else if (added)
                PenumbraReload.Run(pi,dir);
            PlaceRefit(snapshot.Root,dir,"vanilla",force:true);
            synced="";
            if(background)
            {
                // A background size is for another appearance. Keep any valid
                // current size, or park a newly installed fit on the empty option.
                if(!collectionSettings.GetValueOrDefault(dir).Enabled)
                    ApplySettings(snapshot.Collection,dir,RefitModLayout.NoFit);
            }
            else
            {
                ApplySettings(snapshot.Collection,dir,option);
                if(AppearanceTrace.Enabled)AppearanceTrace.Record("refit-selected",()=>new {
                    collection=AppearanceTrace.Digest(snapshot.Collection.ToString()),
                    game=AppearanceTrace.Game(item.Output),slot=item.Slot,revision=AppearanceTrace.Digest(item.Revision),
                    optionKey=AppearanceTrace.Digest(option)});
            }
        }
        if(background)return;
        AppearanceTrace.Record("refits",()=>new {collection=AppearanceTrace.Digest(snapshot.Collection.ToString()),
            revision=AppearanceTrace.Digest(snapshot.Key),count=batch.Fits.Count,errors=batch.Errors.Count,exports=batch.Exports.Count});
        committed = snapshot.Key;
        Status = $"Equipped fits: {batch.Fits.Count}. Standalone mods: {batch.Exports.Count}." + (batch.Errors.Count > 0 ? $" Skipped: {batch.Errors.Count}. See Dalamud log." : "");
        RequestRedraw();
    }

    private void InstallStandalone(Snapshot snapshot,Export export,Dictionary<string,string> mods)
    {
        string directory=export.Directory;
        string source=Path.GetFileName(export.Source.Directory);
        if(ProtectedOverride(directory)) return;
        if(!mods.ContainsKey(directory))
        {
            Ok(pi.GetIpcSubscriber<string,int>("Penumbra.AddMod.V5").InvokeFunc(directory));
        }
        else PenumbraReload.Run(pi,directory);
        PlaceFamilyMod(snapshot.Root,directory,force:true);
        var generated=StandaloneRefit.ReadManifest(Path.Combine(snapshot.Root,directory));
        if(RefitModLayout.EnsureEmptySize(generated))
        {
            ManagedBody.Write(Path.Combine(snapshot.Root,directory,"meta.json"),generated);
            PenumbraReload.Run(pi,directory);
        }
        var previousSettings=collectionSettings.GetValueOrDefault(directory).Options??export.Source.Settings;
        var settings=CustomFitOptions.Selections(generated,previousSettings,snapshot.Custom);
        settings[RefitModLayout.Sizes]=[RefitModLayout.SizeFromPreset(snapshot.Preset)];
        void Enabled(string mod,bool enabled)
        {
            Ok(pi.GetIpcSubscriber<Guid,string,string,bool,int>("Penumbra.TrySetMod.V5")
                .InvokeFunc(snapshot.Collection,mod,"",enabled));
            var (code,state)=pi.GetIpcSubscriber<Guid,string,string,bool,bool,int,
                (int,(bool,int,Dictionary<string,List<string>>,bool,bool)?)>("Penumbra.GetCurrentModSettingsWithTemp")
                .InvokeFunc(snapshot.Collection,mod,"",false,false,0);
            Ok(code);
            if(state?.Item1!=enabled) throw new IOException("Penumbra did not apply the requested enabled state for "+mod);
        }
        var previous=new List<string>();
        foreach(var mod in mods.Keys.Where(d=>d!=directory && collectionSettings.GetValueOrDefault(d).Enabled))
        {
            if(mod==source) { previous.Add(mod);continue; }
            if(!mod.StartsWith(StandaloneRefit.Prefix,StringComparison.Ordinal) && !mod.StartsWith("AF Family Fit ",StringComparison.Ordinal)) continue;
            string file=Path.Combine(snapshot.Root,mod,"meta.json");
            if(!File.Exists(file)) continue;
            using var metadata=JsonDocument.Parse(File.ReadAllBytes(file));
            var root=metadata.RootElement;
            if(!root.TryGetProperty("Identifier",out var identifier) || identifier.GetGuid()!=StandaloneRefit.Identity(mod)) continue;
            string? original=root.TryGetProperty("AetherformSource",out var currentSource) ? currentSource.GetString() :
                root.TryGetProperty("FamilySourceDirectory",out var legacySource) ? legacySource.GetString() : null;
            if(string.Equals(original,source,StringComparison.OrdinalIgnoreCase) && !ProtectedOverride(mod)) previous.Add(mod);
        }
        bool wasEnabled=collectionSettings.GetValueOrDefault(directory).Enabled;
        StandaloneRefit.Activate(() =>
        {
            Ok(pi.GetIpcSubscriber<Guid,string,string,int,int>("Penumbra.TrySetModPriority.V5")
                .InvokeFunc(snapshot.Collection,directory,"",export.Priority));
            foreach(var (group,options) in settings)
                Ok(pi.GetIpcSubscriber<Guid,string,string,string,IReadOnlyList<string>,int>("Penumbra.TrySetModSettings.V5")
                    .InvokeFunc(snapshot.Collection,directory,"",group,options));
        },value=>Enabled(directory,value),wasEnabled,
            previous.Select(mod=>(Action<bool>)(value=>Enabled(mod,value))).ToArray(),
            ex=>log.Warning(ex,"Could not restore a mod after standalone activation failed"));
        synced="";
    }

    private void PlaceFamilyMod(string root,string directory,bool force=false)
        =>PlaceRefit(root,directory,"family",force);

    private void PlaceRefit(string root,string directory,string sourceKind,bool force=false)
    {
        string folder=Path.Combine(root,directory),key=folder+"|"+customCurrent.CatalogRevision;
        // Reload can recreate Penumbra's tree entry at its root. A successful
        // placement before regeneration does not establish its current path.
        if(!force&&(organizedRefitMods.Contains(key)||placements.Waiting(folder)))return;
        string path=Path.Combine(folder,"meta.json");
        if(!File.Exists(path))return;
        var meta=ManagedBody.ReadJson(path);
        if(sourceKind=="vanilla"&&(!Guid.TryParse(meta["Identifier"]?.GetValue<string>(),out var id)||
            id!=new Guid(SHA256.HashData(Encoding.UTF8.GetBytes(directory)).AsSpan(0,16))))return;
        string fitKind=RefitStorage.Automatic,sourceBody=meta["AetherformSourceBody"]?.GetValue<string>()??RefitStorage.Topology(sourceKind);
        string leaf=directory;
        void ReadRecipe(CustomFitRecipe? recipe)
        {
            if(recipe==null)return;
            sourceBody=RefitStorage.Topology(recipe.SourceKind,recipe.SourceBody);
            if(recipe.FitKind==RefitStorage.Manual)fitKind=RefitStorage.Manual;
        }
        if(sourceKind=="vanilla")
        {
            string stem=directory["AF Vanilla Fit ".Length..],gamePath=$"chara/equipment/e{stem.Substring(6,4)}/model/{stem}.mdl";
            if(customCurrent.Bundles.Any(b=>b.Recipe.GamePath==gamePath && b.Recipe.SourceKind=="vanilla"))
                ReadRecipe(customCurrent.Match(gamePath,"vanilla",Game(gamePath))?.Recipe);
            leaf=(meta["Name"]?.GetValue<string>()??stem)+" ("+stem+")";
        }
        else
        {
            string? original=meta["AetherformSource"]?.GetValue<string>()??meta["FamilySourceDirectory"]?.GetValue<string>();
            if(original!=null && Directory.Exists(Path.Combine(root,original)))
                foreach(var file in FamilyRefit.ResolveFiles(Path.Combine(root,original),RefitModLayout.SourceSettings(meta)))
                    if(customCurrent.Bundles.Any(b=>b.Recipe.GamePath==file.Key && b.Recipe.SourceKind=="family") && File.Exists(file.Value))
                        ReadRecipe(customCurrent.Match(file.Key,"family",File.ReadAllBytes(file.Value))?.Recipe);
        }
        if(fitKind!=RefitStorage.Manual&&meta["AetherformFitKind"]?.GetValue<string>()!=RefitStorage.Manual)
        {
            if(!RefitStorage.TryHasManualEdits(meta,folder,out var edited))
            {
                organizedRefitMods.Remove(key);
                // Family mods already pass through placement every poll.
                if(sourceKind=="vanilla")placements.Defer(root,directory,Environment.TickCount64);
                return;
            }
            if(edited)fitKind=RefitStorage.Manual;
        }
        placements.Complete(folder);
        if(RefitStorage.Stamp(meta,fitKind,sourceKind,sourceBody))Write(path,JsonSerializer.SerializeToUtf8Bytes(meta,new JsonSerializerOptions{WriteIndented=true}));
        string destination=RefitStorage.Folder(meta["AetherformFitKind"]!.GetValue<string>(),sourceKind,meta["AetherformSourceBody"]!.GetValue<string>());
        Ok(pi.GetIpcSubscriber<string,string,string,int>("Penumbra.SetModPath.V5")
            .InvokeFunc(directory,"",destination+"/"+leaf));
        organizedRefitMods.Add(key);
    }

    private static void Ok(int result)
    {
        if (result is not (0 or 1)) throw new InvalidOperationException($"Penumbra refit registration returned {result}.");
    }

    public void Reset() { missingSizes.Clear();libraryVersion="";libraryPoll=0;LibraryStatus="";failures.Reset();jobStop?.Cancel();synced=""; committed=""; if(job == null) queue.Clear(); }
    public void Dispose()
    {
        stop.Cancel();
        customFits.Dispose();runtime.Dispose();
        try { job?.GetAwaiter().GetResult(); }
        catch (OperationCanceledException) { }
        finally { jobStop?.Dispose(); stop.Dispose(); }
    }
}
