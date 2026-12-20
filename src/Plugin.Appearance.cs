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
    private long appearanceRevision;
    private string appearanceStatus = "";
    private sealed record Build(string Key,Task<AppearanceResult> Task);
    private sealed record Published(string Key,string Inputs,long CheckAt);
    private readonly Dictionary<Guid,Build> appearanceJobs=[];
    private readonly HashSet<Guid> waitingForAppearance=[];
    private readonly Dictionary<Guid,Published> appearanceVersions=[];
    private readonly SyncedResources appearanceResources=new();
    private void ResetAppearance()
    {
        waitingForAppearance.Clear();appearanceJobs.Clear();appearanceVersions.Clear();appearanceCollections.Clear();
        appearancePublished.Clear();appearanceRevision++;
        nativeInputs=new();inputCheck=null;inputRevision++;
    }
    private void PublishAppearance(Guid id,Dictionary<string,string> files)
    {
        Check(pi.GetIpcSubscriber<string,Guid,Dictionary<string,string>,string,int,int>("Penumbra.AddTemporaryMod.V5")
            .InvokeFunc(AppearanceTag,id,files,"",AppearancePriority));
        appearanceCollections.Add(id);
        AppearanceTrace.Published(id,"appearance",files,AppearancePriority);
    }
    private readonly HashSet<Guid> appearanceCollections = [];
    private readonly Dictionary<Guid,Dictionary<string,string>> appearancePublished = [];
    private WardrobePreviewLedger? appearanceLedger;
    private sealed record AppearanceResult(string Inputs,Dictionary<string,string>? Files);

    private void InitializeAppearance(string config)
    {
        string folder = Path.Combine(config, "appearance"); Directory.CreateDirectory(folder);
        appearanceLedger = new(Path.Combine(folder, "owned-collections.json"));
        appearanceStatus="Loading appearance options…";
        appearanceLoad=background.Track(Task.Run(()=>
        {
            using var stream = typeof(Plugin).Assembly.GetManifestResourceStream("Aetherform.appearance.zip") ?? throw new InvalidDataException("The appearance catalogue is missing.");
            using var bytes = new MemoryStream(); stream.CopyTo(bytes); string archive = Path.Combine(folder, AppearanceAssets.Hash(bytes.ToArray()) + ".zip");
            downloadLifetime.Token.ThrowIfCancellationRequested();
            AppearanceAssets.EnsureFile(archive, bytes.ToArray(), Path.GetFileNameWithoutExtension(archive));
            return new AppearanceAssets(archive,folder,downloadLifetime.Token);
        },downloadLifetime.Token));
    }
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
        AppearanceTrace.Record("removed",()=>new {collection=AppearanceTrace.Digest(collection.ToString()),layer="appearance"});
    }
    private void FinishAppearanceLoad()
    {
        if(appearanceLoad is {IsCompleted:true} loaded)
        {
            appearanceLoad=null;
            try { appearance=loaded.GetAwaiter().GetResult();appearanceStatus=""; }
            catch(Exception ex) { appearanceStatus=ex.GetBaseException().Message;log.Warning(ex,"Could not load appearance options"); }
        }
    }
    private void PollAppearance(string root)
    {
        if (appearance == null) return;
        CleanupAppearanceSelf(); ScanWardrobeMods();
        var local = pi.GetIpcSubscriber<int,(bool,bool,(Guid,string))>("Penumbra.GetCollectionForObject.V5").InvokeFunc(0);
        Guid source = local.Item1 ? local.Item3.Item1 : Guid.Empty;
        if(AppearanceTarget.Migrate(profiles.Presets.Miqote,collections.Keys,source))
        {
            Save();if(editBook!=null)AppearanceTarget.Migrate(editBook.Miqote,collections.Keys,source);
        }
        CheckNativeInputs();
        foreach(var id in appearanceVersions.Keys.Concat(appearanceJobs.Keys).Concat(appearancePublished.Keys).Distinct().Except(collections.Keys).ToArray())
        {
            appearanceJobs.Remove(id);appearanceVersions.Remove(id);
            appearanceCollections.Remove(id);appearancePublished.Remove(id);
        }
        waitingForAppearance.Clear();
        string? error=null;
        foreach(var id in collections.Keys.Where(id=>id!=Guid.Empty))
        {
            try
            {
                if(Book(id) is {} prepared&&preparedActive.Contains(id))
                {
                    if(id==source){FollowSkin(id,prepared);FollowLegacyTattoo(id,prepared);}
                    continue;
                }
                // During migration the legacy mod already supplies composed
                // materials. Do not feed them back through the overlay writer.
                if(LegacySettings(id) is {Enabled:true})continue;
                PollCollection(id,root,id==source&&id==wardrobeLivePresetSource,id==source&&LegacyTattooEnabled);
            }
            catch(AppearancePreparingException){waitingForAppearance.Add(id);}
            catch(Exception ex)
            {
                error=ex.GetBaseException().Message;
                AppearanceTrace.Record("appearance-failed",()=>new {collection=AppearanceTrace.Digest(id.ToString()),error=ex.GetType().Name});
                log.Warning(ex,"Appearance update failed for {Collection}",id);
            }
        }
        appearanceStatus=error??(appearanceJobs.Count==0&&waitingForAppearance.Count==0?"":"Preparing appearance resources…");
    }

    private void PollCollection(Guid id,string root,bool live,bool marked)
    {
        // A failed restore leaves the last good files available for the next poll.
        appearancePublished.TryGetValue(id,out var previous);
        // A deleted fallback mod invalidates the published paths even when
        // neither the source inputs nor the preset changed.
        if(previous!=null&&body==null&&!File.Exists(Path.Combine(root,SyncedResources.FallbackDirectory,"meta.json"))&&
           previous.Values.Any(path=>path.StartsWith(Path.Combine(root,SyncedResources.FallbackDirectory)+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase)))
        {
            RemoveAppearance(id);
            appearanceJobs.Remove(id);appearanceVersions.Remove(id);appearancePublished.Remove(id);
            nativeJobs.Clear();inputRevision++;
            previous=null;
            log.Warning("Rebuilding deleted appearance resources for {Collection}",id);
        }
        if(previous!=null&&!appearanceCollections.Contains(id))
            PublishAppearance(id,previous);
        if(live&&wardrobeNativeState!=null&&wardrobeNativeGlobals!=LiveRevision(id))
        {
            var activePreset=NativeWardrobePreset(id,wardrobeNativeState);
            wardrobeNativeFiles=NativeWardrobeFiles(id,activePreset,wardrobeNativeBody,null,BakeLook(id,activePreset));
            wardrobeNativeGlobals=LiveRevision(id);
        }
        var options=profiles.Presets.Miqote;
        var preset=profiles.Presets.Assignments.GetValueOrDefault(id) is {} assigned?profiles.Presets.Items.GetValueOrDefault(assigned):null;
        bool tails=AppearanceTarget.Includes(options.TailCollections,id);
        bool ears=options.ReplacementEars&&AppearanceTarget.Includes(options.EarCollections,id);
        bool tips=ears&&(preset?.HighlightTips??options.HighlightTips);
        bool overlays=preset!=null&&(preset.Overlays.Values.Any(v=>v.Enabled)||bodyActive.ContainsKey(id)&&UsesPores(preset));
        var native=live?wardrobeNativeFiles:null;
        if(!tails&&!ears&&!overlays&&native is not {Count:>0})
        {
            appearanceJobs.Remove(id);appearanceVersions.Remove(id);
            if(appearanceCollections.Contains(id))
            {
                RemoveAppearance(id);appearancePublished.Remove(id);appearanceRevision++;RedrawCollection(id);
            }
            return;
        }
        var bake=overlays?BakeLook(id,preset!):null;
        var watched=nativeInputs;
        string key=JsonSerializer.Serialize(new {root,body,tails,ears,tips,native,marked,inputRevision,
            bakeKey=bake==null?"":JsonSerializer.Serialize(bake,new JsonSerializerOptions{IncludeFields=true}),
            overlays=overlays?preset!.Overlays:null,order=overlays?preset!.OverlayOrder:null,
            pores=overlays&&UsesPores(preset!),active=bodyActive.GetValueOrDefault(id).Key});
        if(appearanceJobs.TryGetValue(id,out var job))
        {
            if(!job.Task.IsCompleted)return;
            appearanceJobs.Remove(id);
            AppearanceTrace.Record("appearance-job",()=>new {collection=AppearanceTrace.Digest(id.ToString()),current=job.Key==key,failed=job.Task.IsFaulted});
            if(job.Key==key)
            {
                var result=job.Task.GetAwaiter().GetResult();
                if(result.Files is {} files)
                {
                    if(body==null&&files.Count>0)files=PublishableFiles(files);
                    if(previous==null || !PresetPlan.SameMap(previous,files,static (a,b)=>a==b))
                    {
                        if(files.Count==0){RemoveAppearance(id);appearancePublished.Remove(id);}
                        else {PublishAppearance(id,files);appearancePublished[id]=files;}
                        if(previous!=null||files.Count>0){appearanceRevision++;RedrawCollection(id);}
                    }
                }
                appearanceVersions[id]=new(key,result.Inputs,Environment.TickCount64+15000);
                return;
            }
        }
        appearanceVersions.TryGetValue(id,out var prior);
        if(prior?.Key==key && (prior.CheckAt>Environment.TickCount64||!overlays&&!ears))return;
        if(appearanceJobs.Count>=3){waitingForAppearance.Add(id);return;}
        var assets=appearance!;
        var materials=overlays?assets.Manifest.OverlayMaterials.Concat(UsesPores(preset!)?FaceMaterials():[])
            .Append("shader/sm5/shpk/skin.shpk").Distinct().ToArray():Array.Empty<string>();
        var candidates=materials.Concat(ears?assets.Manifest.Models.Keys:[]).Distinct().ToArray();
        long started=diagnostics?System.Diagnostics.Stopwatch.GetTimestamp():0;
        var resolved=new Dictionary<string,string>();
        if(candidates.Length>0)WithoutNativeAppearance(id,()=>
        {
            foreach(var batch in candidates.Chunk(4096))
            {
                var (code,paths,_)=pi.GetIpcSubscriber<Guid,string[],string[],(int,string[],string[][])>("Penumbra.ResolvePaths").InvokeFunc(id,batch,[]);
                Check(code);
                if(paths.Length!=batch.Length)throw new InvalidDataException("Incomplete appearance source resolution.");
                for(int i=0;i<batch.Length;i++)resolved[batch[i]]=CleanInput(id,batch[i],paths[i]);
            }
            return true;
        });
        if(diagnostics)log.Debug("Appearance capture {Collection}, {Paths} paths in {Elapsed} ms",id,resolved.Count,System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalMilliseconds);
        var snapshot=overlays?preset!.Copy():null;
        var token=downloadLifetime.Token;
        var directory=body;
        var config=pi.GetPluginConfigDirectory();
        var task=background.Track(Task.Run(()=>
        {
            var inputs=InputFiles.Signature(resolved,token);
            if(prior?.Key==key&&prior.Inputs==inputs&&previous!=null&&
                previous.Values.All(f=>!Path.IsPathFullyQualified(f)||File.Exists(f)))return new AppearanceResult(inputs,null);
            var files=new Dictionary<string,string>();
            if(tails)foreach(var pair in assets.Files(assets.Manifest.Tails))files[pair.Key]=pair.Value;
            if(ears)
            {
                foreach(var pair in assets.Files(assets.Manifest.ReplacementEars))files[pair.Key]=pair.Value;
                foreach(var (game,recipe) in assets.Manifest.Models)
                {
                    token.ThrowIfCancellationRequested();
                    string path=resolved[game];
                    if(!path.Equals(game,StringComparison.OrdinalIgnoreCase)&&
                        (!Path.IsPathFullyQualified(path)||AppearanceAssets.Hash(File.ReadAllBytes(path))!=recipe.SourceHash))continue;
                    var bytes=ReadGameFile(game);
                    if(bytes==null||AppearanceAssets.Hash(bytes)!=recipe.SourceHash)throw new InvalidDataException("Ear source changed: "+game);
                    files[game]=assets.Generate(recipe,bytes);
                }
                if(tips)foreach(var pair in assets.Files(assets.Manifest.HighlightTips))files[pair.Key]=pair.Value;
            }
            if(snapshot!=null)
            {
                var captured=new Dictionary<string,byte[]?>();
                foreach(var game in materials)
                {
                    token.ThrowIfCancellationRequested();
                    string path=game=="shader/sm5/shpk/skin.shpk"?game:resolved[game];
                    captured[game]=Path.IsPathFullyQualified(path)?File.ReadAllBytes(path):ReadGameFile(path);
                }
                foreach(var pair in assets.Overlays(snapshot.Overlays,path=>captured.TryGetValue(path,out var value)?value:bake==null?null:BakeInput(id,path,watched,token),OverlayList.Rows(snapshot),bake,token))files[pair.Key]=pair.Value;
                if(UsesPores(snapshot))ApplyPores(assets,files,captured);
            }
            if(native!=null)foreach(var pair in native)files[pair.Key]=pair.Value;
            if(marked)foreach(var pair in assets.LegacyMaterials(files))files[pair.Key]=pair.Value;
            token.ThrowIfCancellationRequested();
            return new AppearanceResult(inputs,appearanceResources.Prepare(root,directory,config,files));
        },token));
        appearanceJobs[id]=new(key,task);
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
        foreach (Guid id in appearanceCollections.ToArray()) try { RemoveAppearance(id); } catch (Exception ex) { log.Warning(ex,"Could not release appearance collection"); }
        try { CleanupAppearanceSelf(); } catch (Exception ex) { log.Warning(ex,"Appearance collection remains journalled for cleanup"); }
    }
}
