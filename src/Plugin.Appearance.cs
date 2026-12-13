using System.Text;
using System.Text.Json;

namespace Aetherform;

public sealed partial class Plugin
{
    private AppearanceAssets? appearance;
    private Task<AppearanceAssets>? appearanceLoad;
    // Native materials must win over wardrobe body redirects and captured morphs.
    private const int AppearancePriority = int.MaxValue - 256;
    private const string AppearanceTag = "Aetherform appearance";
    private string appearanceRevision = "", appearancePending = "";
    private string appearanceStatus = "";
    private Task<AppearanceResult>? appearanceJob;
    private readonly HashSet<Guid> appearanceCollections = [];
    private readonly Dictionary<Guid,Dictionary<string,string>> appearancePublished = [];
    private WardrobePreviewLedger? appearanceLedger;
    private sealed record AppearanceResult(string Revision, Dictionary<Guid, Dictionary<string, string>> Collections);

    private void InitializeAppearance(string config)
    {
        string folder = Path.Combine(config, "appearance"); Directory.CreateDirectory(folder);
        appearanceLedger = new(Path.Combine(folder, "owned-collections.json"));
        appearanceStatus="Loading appearance options…";
        appearanceLoad=Task.Run(()=>
        {
            using var stream = typeof(Plugin).Assembly.GetManifestResourceStream("Aetherform.appearance.zip") ?? throw new InvalidDataException("The appearance catalogue is missing.");
            using var bytes = new MemoryStream(); stream.CopyTo(bytes); string archive = Path.Combine(folder, AppearanceAssets.Hash(bytes.ToArray()) + ".zip");
            downloadLifetime.Token.ThrowIfCancellationRequested();
            AppearanceAssets.EnsureFile(archive, bytes.ToArray(), Path.GetFileNameWithoutExtension(archive));
            return new AppearanceAssets(archive,folder,downloadLifetime.Token);
        },downloadLifetime.Token);
    }
    private Guid AppearanceSource(Guid collection) => collection;
    private void CleanupAppearanceSelf()
    {
        if (appearanceLedger == null || !pi.GetIpcSubscriber<Guid,int>("Penumbra.DeleteTemporaryCollection.V5").HasFunction) return;
        foreach (Guid id in appearanceLedger.Owned)
            appearanceLedger.Delete(id, value => {int code=pi.GetIpcSubscriber<Guid,int>("Penumbra.DeleteTemporaryCollection.V5").InvokeFunc(value);if(!WardrobeContract.PreviewDeleted(code))Check(code);});
    }
    private void RemoveAppearance(Guid collection)
    {
        if (!appearanceCollections.Contains(collection)) return;
        Check(pi.GetIpcSubscriber<string,Guid,int,int>("Penumbra.RemoveTemporaryMod.V5").InvokeFunc(AppearanceTag, collection, AppearancePriority));
        appearanceCollections.Remove(collection);
    }
    private void PollAppearance(string root)
    {
        if(appearanceLoad is {IsCompleted:true} loaded)
        {
            appearanceLoad=null;
            try { appearance=loaded.GetAwaiter().GetResult();appearanceStatus=""; }
            catch(Exception ex) { appearanceStatus=ex.GetBaseException().Message;log.Warning(ex,"Could not load appearance options"); }
        }
        if (appearance == null) return;
        CleanupAppearanceSelf(); ScanWardrobeMods();
        if (wardrobeRevision.Length == 0) return;
        var local = pi.GetIpcSubscriber<int,(bool,bool,(Guid,string))>("Penumbra.GetCollectionForObject.V5").InvokeFunc(0);
        Guid source = local.Item1 ? AppearanceSource(local.Item3.Item1) : Guid.Empty;
        if(AppearanceTarget.Migrate(profiles.Presets.Miqote,collections.Keys,source))
        {
            Save();if(editBook!=null)AppearanceTarget.Migrate(editBook.Miqote,collections.Keys,source);
        }
        if(wardrobeNativeState!=null&&source!=Guid.Empty&&wardrobeNativeGlobals!=source+"|"+NativeWardrobeRevision)
        {
            try{wardrobeNativeFiles=NativeWardrobeFiles(source,NativeWardrobePreset(source,wardrobeNativeState),wardrobeNativeBody);}
            catch(AppearancePreparingException){appearanceStatus="Preparing appearance resources…";return;}
            wardrobeNativeGlobals=source+"|"+NativeWardrobeRevision;
        }
        var options = profiles.Presets.Miqote;
        // Appearance follows persistent Penumbra collections; never reassign the actor.
        var snapshots = new Dictionary<Guid, string>();
        var currentSettings = new Dictionary<Guid, Dictionary<string,(bool Enabled,int Priority,Dictionary<string,List<string>> Options,bool Inherited,bool Temporary)>>();
        foreach (Guid id in collections.Keys.Where(id => id != Guid.Empty))
        {
            var (code, settings) = WardrobeContract.EffectiveSettings(id, pi.GetIpcSubscriber<Guid,bool,bool,int,(int,Dictionary<string,(bool Enabled,int Priority,Dictionary<string,List<string>> Options,bool Inherited,bool Temporary)>?)>("Penumbra.GetAllModSettings").InvokeFunc);
            Check(code); if (settings == null) continue;
            currentSettings[id] = settings;
            snapshots[id] = JsonSerializer.Serialize(settings.OrderBy(p => p.Key).Select(p => new { Mod=p.Key,p.Value.Enabled,p.Value.Priority,p.Value.Options }));
        }
        string revision = AppearanceAssets.Hash(Encoding.UTF8.GetBytes(JsonSerializer.Serialize(new {
            ResourceRoot=Path.GetFullPath(root), options, profiles.Presets.Assignments, Overlays = profiles.Presets.Items.ToDictionary(p => p.Key, p => new{p.Value.Overlays,p.Value.OverlayOrder,p.Value.HighlightTips,Pores=UsesPores(p.Value)}), wardrobeNativeState, wardrobeNativeFiles,
            snapshots, wardrobeRevision, Source = source,
            Body = bodyActive.Select(p => new { Collection=p.Key, Revision=p.Value.Key, p.Value.Priority }).ToArray()
        })));
        if (appearanceJob is { IsCompleted: true } completed)
        {
            appearanceJob = null;
            appearancePending = "";
            try
            {
                var result = completed.GetAwaiter().GetResult();
                if (result.Revision == revision)
                {
                    if(wardrobeNativeFiles.Count>0&&collections.ContainsKey(source))
                    {
                        if(!result.Collections.TryGetValue(source,out var live))result.Collections[source]=live=[];
                        foreach(var pair in wardrobeNativeFiles)live[pair.Key]=pair.Value;
                    }
                    var redraw=appearanceCollections.Union(result.Collections.Keys).Where(id=>
                        !appearancePublished.TryGetValue(id,out var prior)||!result.Collections.TryGetValue(id,out var next)
                        ||prior.Count!=next.Count||next.Any(p=>prior.GetValueOrDefault(p.Key)!=p.Value)).ToArray();
                    foreach (Guid id in appearanceCollections.Except(result.Collections.Keys).ToArray()) RemoveAppearance(id);
                    foreach (var (id, paths) in result.Collections)
                    {
                        Check(pi.GetIpcSubscriber<string,Guid,Dictionary<string,string>,string,int,int>("Penumbra.AddTemporaryMod.V5").InvokeFunc(AppearanceTag,id,PublishableFiles(paths),"",AppearancePriority));
                        appearanceCollections.Add(id);
                        appearancePublished[id]=paths;
                    }
                    foreach(Guid id in appearancePublished.Keys.Except(result.Collections.Keys).ToArray())appearancePublished.Remove(id);
                    appearanceRevision = revision; appearanceStatus = "";
                    RedrawCollections(redraw);
                }
            }
            catch (Exception ex) { appearanceStatus = ex.GetBaseException().Message; log.Warning(ex,"Could not build Aetherform appearance resources"); }
        }
        if (appearanceJob != null || appearanceRevision == revision || appearancePending == revision) return;
        appearancePending = revision;
        // Remove only our overrides before resolving inputs, avoiding recursive material edits.
        foreach (Guid id in appearanceCollections.ToArray()) RemoveAppearance(id);
        var captures = new Dictionary<Guid, Dictionary<string,byte[]?>>();
        var allowed = new Dictionary<Guid, HashSet<string>>();
        string[] modelPaths = appearance.Manifest.Models.Keys.ToArray();
        string[] materialPaths = appearance.Manifest.OverlayMaterials.Concat(profiles.Presets.Items.Values.Any(UsesPores)?FaceMaterials():[]).Append("shader/sm5/shpk/skin.shpk").Distinct().ToArray();
        try
        {
        foreach (Guid id in currentSettings.Keys)
        {
            bool overlays = profiles.Presets.Assignments.GetValueOrDefault(id) is {} assigned && profiles.Presets.Items.TryGetValue(assigned,out var p) && (p.Overlays.Any(o => o.Value.Enabled)||bodyActive.ContainsKey(id)&&UsesPores(p));
            if (overlays)
            {
                var inputs = new Dictionary<string,byte[]?>();
                var (code, paths, _) = pi.GetIpcSubscriber<Guid,string[],string[],(int,string[],string[][])>("Penumbra.ResolvePaths").InvokeFunc(id,materialPaths,[]);
                Check(code); if (paths.Length != materialPaths.Length) throw new InvalidDataException("Incomplete overlay source resolution.");
                for (int i = 0; i < paths.Length; i++) inputs[materialPaths[i]] = materialPaths[i]=="shader/sm5/shpk/skin.shpk"
                    ?gameData.GetFile(materialPaths[i])?.Data
                    :Path.IsPathFullyQualified(paths[i]) ? File.ReadAllBytes(paths[i]) : gameData.GetFile(paths[i])?.Data;
                captures[id] = inputs;
            }
            if (AppearanceTarget.Includes(options.EarCollections,id) && options.ReplacementEars)
            {
                var accepted = new HashSet<string>();
                foreach (var batch in modelPaths.Chunk(4096))
                {
                    var (code, paths, _) = pi.GetIpcSubscriber<Guid,string[],string[],(int,string[],string[][])>("Penumbra.ResolvePaths").InvokeFunc(id,batch,[]);
                    Check(code); if (paths.Length != batch.Length) throw new InvalidDataException("Incomplete ear source resolution.");
                    for (int i = 0; i < paths.Length; i++)
                        if (paths[i].Equals(batch[i],StringComparison.OrdinalIgnoreCase) || Path.IsPathFullyQualified(paths[i]) && AppearanceAssets.Hash(File.ReadAllBytes(paths[i])) == appearance.Manifest.Models[batch[i]].SourceHash)
                            accepted.Add(batch[i]);
                }
                allowed[id] = accepted;
            }
        }
        }
        catch
        {
            appearancePending="";throw;
        }
        finally
        {
            // Generation can fail or be superseded. Keep the last working resources
            // visible until a complete replacement has been prepared.
            foreach(var (id,files) in appearancePublished.Where(p=>collections.ContainsKey(p.Key)))
            {
                Check(pi.GetIpcSubscriber<string,Guid,Dictionary<string,string>,string,int,int>("Penumbra.AddTemporaryMod.V5").InvokeFunc(AppearanceTag,id,PublishableFiles(files),"",AppearancePriority));
                appearanceCollections.Add(id);
            }
        }
        var presetBook = CopyBook(profiles.Presets); var known = currentSettings.Keys.ToArray();
        appearanceStatus = "Preparing appearance resources…";
        appearanceJob = Task.Run(() => BuildAppearance(revision,presetBook,known,captures,allowed),downloadLifetime.Token);
    }
    private AppearanceResult BuildAppearance(string revision, PresetBook book, Guid[] known,
        Dictionary<Guid,Dictionary<string,byte[]?>> inputs, Dictionary<Guid,HashSet<string>> allowed)
    {
        var assets = appearance!; var options = book.Miqote;
        var tails = options.TailCollections is not {Count:>0} ? [] : assets.Files(assets.Manifest.Tails);
        var ears = new Dictionary<string,string>();
        if (options.EarCollections is {Count:>0} && options.ReplacementEars)
        {
            ears = assets.Files(assets.Manifest.ReplacementEars);
            foreach (var (game,recipe) in assets.Manifest.Models)
            {
                downloadLifetime.Token.ThrowIfCancellationRequested();
                byte[]? bytes = gameData.GetFile(game)?.Data;
                if (bytes == null || AppearanceAssets.Hash(bytes) != recipe.SourceHash) throw new InvalidDataException("Ear source changed: " + game + ". Update the ear recipes for this game version.");
                ears[game] = assets.Generate(recipe,bytes);
            }
        }
        Dictionary<string,string> Ears(Guid collection)
        {
            var paths=ears.Where(p => !assets.Manifest.Models.ContainsKey(p.Key) || allowed.GetValueOrDefault(collection)?.Contains(p.Key) == true).ToDictionary(p => p.Key,p => p.Value);
            bool highlights=book.Assignments.GetValueOrDefault(collection) is {} id&&book.Items.TryGetValue(id,out var p)?p.HighlightTips??options.HighlightTips:options.HighlightTips;
            if(options.ReplacementEars&&highlights)foreach(var pair in assets.Files(assets.Manifest.HighlightTips))paths[pair.Key]=pair.Value;
            return paths;
        }
        var result = new Dictionary<Guid,Dictionary<string,string>>();
        foreach (Guid id in known)
        {
            var paths = new Dictionary<string,string>();
            if (AppearanceTarget.Includes(options.TailCollections,id)) foreach (var pair in tails) paths[pair.Key] = pair.Value;
            if (AppearanceTarget.Includes(options.EarCollections,id)) foreach (var pair in Ears(id)) paths[pair.Key] = pair.Value;
            if (book.Assignments.GetValueOrDefault(id) is {} assigned && book.Items.TryGetValue(assigned,out var preset) && inputs.TryGetValue(id,out var captured))
            {
                foreach (var pair in assets.Overlays(preset.Overlays,path => captured.GetValueOrDefault(path),OverlayList.Rows(preset))) paths[pair.Key] = pair.Value;
                if(UsesPores(preset))ApplyPores(assets,paths,captured);
            }
            if (paths.Count > 0) result[id] = paths;
        }
        return new(revision,result);
    }
    private static bool UsesPores(AetherPreset preset)=>preset.Shapes.GetValueOrDefault("shape:f:surface:Skin Materials")=="Pores";
    private string[]? faceMaterials;
    private string[] FaceMaterials()=>faceMaterials??=(
        from race in new[]{"0201","0401","0601","0801","1001","1401","1801"}
        from clan in new[]{0,100}
        from face in Enumerable.Range(1,8)
        let id=(clan+face).ToString("D4")
        let path=$"chara/human/c{race}/obj/face/f{id}/material/mt_c{race}f{id}_fac_a.mtrl"
        where gameData.FileExists(path)
        select path).ToArray();

    private static void ApplyPores(AppearanceAssets assets,Dictionary<string,string> paths,Dictionary<string,byte[]?> inputs)
    {
        foreach(var (game,source) in inputs)
        {
            if(!game.EndsWith("_fac_a.mtrl",StringComparison.Ordinal)||source==null)continue;
            // Clan mark cleanup authenticates the unmodified game material.
            // Change the finish on the composed material, retaining its samplers.
            var composed=paths.TryGetValue(game,out var file)?File.ReadAllBytes(file):source;
            if(AppearanceMaterial.Pores(composed) is not {} patched)continue;
            paths[game]=assets.Store(patched,".mtrl");
        }
    }

    private void DisposeAppearance()
    {
        if(appearanceLoad!=null)try{appearanceLoad.GetAwaiter().GetResult();}catch(OperationCanceledException){}catch(Exception ex){log.Warning(ex,"Appearance loading ended during unload");}
        if (appearanceJob != null) try { appearanceJob.GetAwaiter().GetResult(); } catch (OperationCanceledException) { } catch (Exception ex) { log.Warning(ex,"Appearance generation ended during unload"); }
        foreach (Guid id in appearanceCollections.ToArray()) try { RemoveAppearance(id); } catch (Exception ex) { log.Warning(ex,"Could not release appearance collection"); }
        try { CleanupAppearanceSelf(); } catch (Exception ex) { log.Warning(ex,"Appearance collection remains journalled for cleanup"); }
    }
}
