using System.Text.Json;
using System.Text.Json.Nodes;

namespace Aetherform;

public sealed partial class Plugin
{
    private sealed class Preparation(Guid source,string root,Dictionary<string,string>[] states,bool dry,bool standalone)
    {
        internal readonly Guid Source=source;
        internal readonly string Root=root;
        internal readonly Dictionary<string,string>[] States=states;
        internal readonly bool Dry=dry,Standalone=standalone;
        internal readonly CancellationTokenSource Stop=new();
        internal Task<AppearanceBook.Builder>? Starting;
        internal AppearanceBook.Builder? Builder;
        internal Task? Writing;
        internal Task<bool>? Checking;
        internal string CheckedKey="";
        internal readonly long Started=Environment.TickCount64;
        internal Task<AppearanceBook.Publication>? Publishing;
        internal int Index,Missing;
        internal long Next;
        internal string? Selection,LegacyKey,ReplaceWorn;
        internal string Directory="",Library="";
        internal string? PrivateSource;
        internal string Revision="";
        internal readonly HashSet<string> Keys=[];
    }

    private Preparation? preparation;
    private string preparationStatus="";
    private readonly Dictionary<Guid,AppearanceBook> preparedBooks=[];
    private readonly Dictionary<Guid,string> liveKeys=[];
    private readonly Dictionary<Guid,string> liveGear=[];
    private int preparedGeneration;
    private readonly Dictionary<Guid,string> standaloneKeys=[];
    private readonly HashSet<Guid> preparedActive=[];
    private bool unloading;
    private string? failedPreparation;
    private Guid failedSource;
    private readonly HashSet<Guid> pendingStandalone=[];
    private readonly Dictionary<Guid,Dictionary<string,string>> pendingLive=[];
    private void RefreshStandalone(Guid id)
    {
        if(!preparedActive.Contains(id))return;
        standaloneKeys.Remove(id);
        if(profiles.Presets.Assignments.GetValueOrDefault(id)==null)
        {
            pendingStandalone.Remove(id);
            if(!liveKeys.ContainsKey(id))LeavePrepared(id);
        }
        else pendingStandalone.Add(id);
    }
    private string preparedRoot="";
    private const string PrepareEndpoint="Aetherform.PrepareAppearanceOptions.V1";

    private string PreparationRequest(string request)
    {
        try
        {
            if(request=="migration")
            {
                var ready=!bodyNeedsUpdate&&!missingCatalogue&&body!=null&&bodyCatalog!=null&&appearance!=null&&bank!=null&&preparation==null&&!Busy;
                var source=ready?WardrobeSource():Guid.Empty;
                var needed=ready&&source!=Guid.Empty&&Book(source)?.Libraries.GetValueOrDefault(source)!=LibraryVersion;
                return JsonSerializer.Serialize(new {ready,needed,source,session=wardrobeSession});
            }
            if(request=="cancel")CancelPreparation();
            else if(request!="status")
            {
                if(preparation!=null)throw new InvalidOperationException("An appearance save is already running.");
                using var json=JsonDocument.Parse(request);
                var states=json.RootElement.GetProperty("states").Deserialize<Dictionary<string,string>[]>()??[];
                if(states.Length>4096||states.Any(s=>s==null||s.Any(p=>p.Value==null)))throw new InvalidDataException("Invalid appearance list.");
                StartPreparation(WardrobeSource(),states,json.RootElement.GetProperty("dry").GetBoolean(),false);
                if(preparation!=null)preparation.Library=LibraryVersion;
            }
            return JsonSerializer.Serialize(new {busy=preparation!=null,message=preparationStatus});
        }
        catch(Exception ex){return JsonSerializer.Serialize(new {busy=false,message=ex.Message});}
    }

    // Bump only when generated appearance semantics change. Keep the first
    // unified release's key compatible across unrelated plugin updates.
    private const string AppearanceSchema="private-skin-v2-pivots";
    private string LibraryVersion=>bodyDataRevision+"|"+AppearanceSchema+(profiles.BakeLocalSkin?"|bake-v1":"");

    private void StartPreparation(Guid source,Dictionary<string,string>[] states,bool dry,bool standalone)
    {
        if(preparation!=null)return;
        if(states.Any(s=>s.ContainsKey("customise:preset")))RefreshCustomise();
        if(missingCatalogue||Busy||body==null||bodyCatalog==null||appearance==null||bank==null)
            throw new InvalidOperationException("Wait for Aetherform body and appearance resources.");
        if(states.Length==0){preparationStatus="No appearance settings to prepare.";return;}
        var root=ModRoot();
        Book(source);
        var job=new Preparation(source,root,states,dry,standalone){Directory=body};
        var folder=Path.Combine(root,body);
        var legacy=LegacySettings(source);
        var archive=Path.Combine(pi.GetPluginConfigDirectory(),"body-sources",bodyDataRevision);
        var token=job.Stop.Token;
        job.Revision=NativeWardrobeRevision+bodyDataRevision+inputRevision;
        job.Starting=background.Track(Task.Run(()=>
        {
            var builder=new AppearanceBook.Builder(folder,token,true);
            if(!dry)
            {
                job.PrivateSource=BodySources.Snapshot(folder,archive,token);
                if(legacy is {Enabled:true} previous)
                    job.LegacyKey=builder.ImportLegacy(Path.Combine(root,AppearanceBook.Folder(source)),previous.Options,source)
                        ??throw new InvalidDataException("Cannot identify the active legacy appearance. Its settings were left intact.");
            }
            return builder;
        },token));
        preparation=job;
        failedPreparation=null;
        preparationStatus="Checking saved appearance options…";
    }
    private void CancelPreparation()
    {
        if(preparation is not {} job)return;
        preparation=null;
        failedSource=job.Source;
        job.Stop.Cancel();
        if(job.Publishing is {} stage)
            background.Track(stage.ContinueWith(t=>{if(t.IsCompletedSuccessfully)t.Result.Dispose();else _=t.Exception;return true;},TaskScheduler.Default));
        job.Stop.Dispose();
        preparationStatus=failedPreparation="Preparation cancelled. Existing options retained.";
    }

    private string KeyFor(Guid id,AetherPreset preset,string layout,SkinLook? bake=null)
    {
        var baseKey=AppearanceBook.Hash(JsonSerializer.Serialize(new {layout,bodyDataRevision,version=AppearanceSchema,
            body=preset.Body.OrderBy(p=>p.Key,StringComparer.Ordinal),shape=preset.Shapes.OrderBy(p=>p.Key,StringComparer.Ordinal),
            preset.Physics,preset.Nails,overlays=preset.Overlays.OrderBy(p=>p.Key,StringComparer.Ordinal),preset.OverlayOrder,preset.HighlightTips,
            morph=preset.Customise?.Revision,global=profiles.Presets.Miqote,collection=id}));
        return bake==null?baseKey:"b1-"+AppearanceBook.Hash(baseKey+JsonSerializer.Serialize(bake,new JsonSerializerOptions{IncludeFields=true}));
    }

    private ModState? LegacySettings(Guid id)
    {
        var name=AppearanceBook.Folder(id);
        if(!File.Exists(Path.Combine(ModRoot(),name,"prepared-v1.json"))||
            !pi.GetIpcSubscriber<Dictionary<string,string>>("Penumbra.GetModList").InvokeFunc().ContainsKey(name))return null;
        return ReadSettings(id,name);
    }

    private AppearanceBook? Book(Guid id)
    {
        if(body==null)return null;
        var dir=Path.Combine(ModRoot(),body);
        if(preparedRoot!=dir){preparedRoot=dir;wornPlans.Clear();preparedFits.Clear();migratedSources.Clear();preparedBooks.Clear();preparedActive.Clear();standaloneKeys.Clear();liveKeys.Clear();liveGear.Clear();}
        if(preparedBooks.TryGetValue(id,out var found))return found;
        if(!File.Exists(Path.Combine(dir,"prepared-v1.json"))||Describe(dir).Metadata["AetherformPrepared"]==null)return null;
        var book=preparedBooks.Values.FirstOrDefault()??AppearanceBook.Read(dir);
        if(book.Defaults.TryGetValue(id,out var saved)&&book.Plans.ContainsKey(saved))standaloneKeys[id]=saved;
        if(ReadSettings(id,body) is {Enabled:true} current&&
            current.Options.GetValueOrDefault(AppearanceBook.BaseGroup)?.FirstOrDefault()==AppearanceBook.PreparedBase)preparedActive.Add(id);
        // A deferred or failed restore must remain eligible on the next read.
        if(RestorePreparedFit(id,book))preparedBooks[id]=book;
        return book;
    }

    private readonly Dictionary<Guid,AetherPreset> preparedFits=[];
    private bool UsesSharedShader(Guid id,AppearanceBook book)
    {
        if(body==null||ReadSettings(id,body) is not {Enabled:true} current)return false;
        var name=current.Options.GetValueOrDefault("Shader")?.FirstOrDefault();
        return book.Options["Shader"].Any(o=>o.Name==name&&o.Files.ContainsKey("shader/sm5/shpk/skin.shpk"));
    }

    private bool RestorePreparedFit(Guid id,AppearanceBook book)
    {
        if(!preparedActive.Contains(id))return true;
        if(body==null||bodyCatalog==null||ReadSettings(id,body) is not {Enabled:true} current)return false;
        foreach(var (key,state) in book.Requests.Reverse())
        {
            if(!book.Plans.TryGetValue(key,out var plan)||!AppearanceBook.Groups.Select((g,i)=>
                (g=="Skin"?book.SkinFor(current.Options.GetValueOrDefault(g)?.FirstOrDefault()??"Off",false):current.Options.GetValueOrDefault(g)?.FirstOrDefault()??"Off")==plan[i]).All(ok=>ok))continue;
            if(appearance==null&&WardrobeAppearance.HasChoices(state))return false;
            preparedFits[id]=WardrobePreset(id,state);
            wornPlans[id]=key;
            return true;
        }
        wornPlans.Remove(id);
        // Standalone selections use the assigned preset and have no Loom request.
        return true;
    }

    // Resolve inputs without removing the live overlay. Never use generated
    // output as the source of its own next generation.
    private string CleanInput(Guid source,string game,string resolved)
    {
        var prior=preparedBooks.GetValueOrDefault(source);
        if(appearancePublished.TryGetValue(source,out var old)&&old.TryGetValue(game,out var mapped)
            &&string.Equals(mapped,resolved,StringComparison.OrdinalIgnoreCase))return game;
        if(prior!=null&&Path.IsPathFullyQualified(resolved)&&Path.GetFullPath(resolved).StartsWith(
            Path.Combine(preparedRoot,"files")+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase)&&
            prior.Options[AppearanceBook.Group(game)].Any(o=>o.Files.TryGetValue(game.ToLowerInvariant(),out var path)&&
                string.Equals(Path.Combine(preparedRoot,path),Path.GetFullPath(resolved),StringComparison.OrdinalIgnoreCase)))
            return prior?.Sources.GetValueOrDefault(source)?.GetValueOrDefault(game)??game;
        if(preparedRoot.Length>0&&Path.IsPathFullyQualified(resolved)&&Path.GetFullPath(resolved).StartsWith(
            Path.Combine(Path.GetDirectoryName(preparedRoot)!,AppearanceBook.Folder(source))+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))
            return preparation?.Builder?.Book.Sources.GetValueOrDefault(source)?.GetValueOrDefault(game)??game;
        return resolved;
    }

    private readonly HashSet<Guid> migratedSources=[];
    private void QueueBodyMigration()
    {
        if(body==null||bodyCatalog==null||appearance==null||bank==null||Busy||preparation!=null)return;
        foreach(var (id,assignment) in profiles.Presets.Assignments)
        {
            if(!assignment.HasValue||!collections.ContainsKey(id)||migratedSources.Contains(id))continue;
            var book=Book(id);
            var legacy=LegacySettings(id);
            if(legacy is not {Enabled:true}&&ReadSettings(id,body) is not {Enabled:true})continue;
            migratedSources.Add(id);
            if(legacy is {Enabled:true}||book==null||!preparedActive.Contains(id)||
               (book.Defaults.ContainsKey(id)&&!preparedFits.ContainsKey(id)&&UsesSharedShader(id,book)))
                pendingStandalone.Add(id);
        }
    }

    private void AdvancePreparation()
    {
        if(preparation==null&&pendingLive.Count>0)
        {
            var (source,state)=pendingLive.First();
            pendingLive.Remove(source);
            try{if(liveKeys.ContainsKey(source)&&source==WardrobeSource())StartPreparation(source,[state],false,false);}
            catch(Exception ex){preparationStatus=ex.Message;log.Warning(ex,"Live appearance preparation failed");}
        }
        if(preparation==null&&pendingStandalone.Count>0)
        {
            var next=pendingStandalone.First();
            pendingStandalone.Remove(next);
            try{StartPreparation(next,[new()],false,true);}
            catch(Exception ex){preparationStatus=ex.Message;log.Warning(ex,"Standalone appearance preparation failed");}
        }
        if(preparation is not {} job||Environment.TickCount64<job.Next)return;
        if(missingCatalogue||bodyUpdate!=null)
        {
            CancelPreparation();
            preparationStatus="Waiting for Aetherform body repair.";
            return;
        }
        job.Next=Environment.TickCount64+100;
        try
        {
            if(Environment.TickCount64-job.Started>3600000)throw new TimeoutException("Appearance preparation timed out.");
            if(job.Checking is {IsCompleted:false}||job.Starting is {IsCompleted:false}||job.Writing is {IsCompleted:false}||job.Publishing is {IsCompleted:false})return;
            job.Builder??=job.Starting!.GetAwaiter().GetResult();
            var builder=job.Builder;
            if(job.Writing!=null){job.Writing.GetAwaiter().GetResult();job.Writing=null;job.Index++;}
            if(job.Directory!=body||job.Root!=ModRoot()||(!job.Standalone&&job.Source!=WardrobeSource())||
                job.Revision!=NativeWardrobeRevision+bodyDataRevision+inputRevision)
                throw new InvalidOperationException("Appearance inputs changed. Save again.");
            var id=job.Source;
            var token=job.Stop.Token;
            if(job.Index<job.States.Length)
            {
                preparationStatus=$"Preparing appearance {job.Index+1} of {job.States.Length}…";
                var state=job.States[job.Index];
                var layout=Layout(state);
                if(layout=="")throw new InvalidDataException("Unsupported body layout.");
                var preset=job.Standalone?profiles.Presets.Items[profiles.Presets.Assignments[id]!.Value].Copy():WardrobePreset(id,state);
                var bake=BakeLook(id,preset,state);
                var key=KeyFor(id,preset,layout,bake);
                if(job.Keys.Contains(key)){job.Index++;return;}
                if(job.CheckedKey!=key)
                {
                    job.CheckedKey=key;
                    job.Checking=background.Track(Task.Run(()=>builder.Current(key),token));
                    return;
                }
                if(job.Checking!=null)
                {
                    var ready=job.Checking.GetAwaiter().GetResult();
                    job.Checking=null;
                    if(bake!=null&&builder.Book.Plans.ContainsKey(key)&&(!ready||!SkinSourcesCurrent(builder.Book,id,key)))
                    {
                        ready=false;
                        nativeJobs.Clear();
                    }
                    if(ready||job.Dry)
                    {
                        job.Selection=key;job.Keys.Add(key);job.Index++;
                        if(!ready)job.Missing++;
                        return;
                    }
                }
                var generated=ShapeFiles(preset,layout);
                if(generated==null)return;
                var folder=Path.Combine(job.Root,body!);
                var catalogue=CachedCatalogue(folder);
                var resolved=ManagedBody.Resolve(catalogue,preset.Body,BodyVariantCount);
                var paths=resolved.Paths(job.PrivateSource??folder);
                ActivateLayout(resolved,layout);
                foreach(var pair in generated)paths[pair.Key]=pair.Value;
                foreach(var pair in NailMaterials.Files(folder,catalogue,preset))paths[pair.Key]=Path.Combine(folder,pair.Value!.GetValue<string>());
                var native=NativeWardrobeFiles(id,preset,paths,builder.Book.InputsFor(id),bake);
                if(bake!=null&&native is NativeFiles baked)
                    builder.Book.SkinSources[key]=baked.Textures;
                var assets=appearance!;
                var metadata=resolved.Data["Manipulations"]!.DeepClone().AsArray();
                var cache=MorphCache;
                job.Selection=key;
                if(!job.Standalone)builder.Book.Requests[key]=new(state);
                job.Keys.Add(key);
                job.Writing=background.Track(Task.Run(()=>
                {
                    var files=CustomiseMorphStore.ApplyForLayout(cache,paths,preset.Customise,
                        path=>{token.ThrowIfCancellationRequested();return ReadGameFile(path)??throw new FileNotFoundException(path);},layout);
                    foreach(var pair in native)files[pair.Key]=pair.Value;
                    builder.Add(key,files,metadata,paths.Values.Concat(builder.Book.InputsFor(id).Values).Concat(builder.Book.SkinSources.GetValueOrDefault(key)?.Values.AsEnumerable()??[]),assets.LegacyMaterials(native));
                    return true;
                },token));
                return;
            }
            if(job.Dry)
            {
                var known=job.Keys.Where(builder.Book.Plans.ContainsKey).Select(key=>builder.Book.Plans[key]).ToArray();
                var counts=AppearanceBook.Groups.Select((g,i)=>g+" "+known.Select(plan=>plan[i]).Where(name=>name!="Off").Distinct().Count());
                preparationStatus=$"Analysis: {job.Keys.Count} distinct requests, {job.Missing} need preparation. Known selections: "+string.Join(", ",counts)+".";
                preparation=null;job.Stop.Dispose();return;
            }
            if(job.Publishing==null)
            {
                if(job.ReplaceWorn!=null)
                {
                    var active=job.Standalone?profiles.Presets.Items[profiles.Presets.Assignments[id]!.Value]:WardrobePreset(id,job.States[0]);
                    if(id!=WardrobeSource()||job.Selection!=KeyFor(id,active,Layout(),BakeLook(id,active)))
                    {
                        CancelPreparation();
                        preparationStatus="Character changed. Waiting for a stable appearance.";
                        observedLook=null;
                        return;
                    }
                }
                if(job.Standalone&&job.Selection!=null)builder.Book.Defaults[id]=job.Selection;
                if(job.Library!="")builder.Book.Libraries[id]=job.Library;
                preparationStatus="Validating prepared appearance files…";
                job.Publishing=background.Track(Task.Run(()=>builder.Stage(job.Dry),token));return;
            }
            using var update=job.Publishing.GetAwaiter().GetResult();
            {
                var directory=job.Directory;
                void Register(bool add)
                {
                    var mods=pi.GetIpcSubscriber<Dictionary<string,string>>("Penumbra.GetModList");
                    if(add||!mods.InvokeFunc().ContainsKey(directory))
                        Check(pi.GetIpcSubscriber<string,int>("Penumbra.AddMod.V5").InvokeFunc(directory));
                    else Check(pi.GetIpcSubscriber<string,string,int>("Penumbra.ReloadMod.V5").InvokeFunc(directory,""));
                    if(!mods.InvokeFunc().ContainsKey(directory))throw new IOException("Penumbra could not load prepared appearance options.");
                }
                update.Commit(Register);
                if(update.Stage==null&&!pi.GetIpcSubscriber<Dictionary<string,string>>("Penumbra.GetModList").InvokeFunc().ContainsKey(directory))
                    Register(true);
                foreach(var other in preparedBooks.Keys.ToArray())preparedBooks[other]=update.Book;
                preparedBooks[id]=update.Book;
                if(job.LegacyKey is {} migrated&&LegacySettings(id) is {Enabled:true})
                {
                    SelectPrepared(id,migrated);
                    log.Information("Migrated the active prepared appearance into the installed body for {Collection}",id);
                }
                if(update.Stage!=null)
                {
                    descriptors.Remove(update.DirectoryPath);
                    preparedGeneration++;
                }
                RestorePreparedFit(id,update.Book);
                if(liveKeys.ContainsKey(id)&&wardrobeLivePresetSource==id&&wardrobeNativeState is {} current)
                {
                    var live=WardrobePreset(id,current);
                    var activeKey=KeyFor(id,live,Layout(current),BakeLook(id,live));
                    if(job.Keys.Contains(activeKey))
                    {
                        SelectPrepared(id,activeKey);
                        liveKeys[id]=activeKey;
                        wardrobeLivePreset=live.Copy();
                    }
                }
                // A library migration can run before Loom has sent a live request.
                // Only replace a still-active old selection with its exact new equivalent.
                if(!job.Standalone&&!liveKeys.ContainsKey(id)&&UsesSharedShader(id,update.Book)&&
                    preparedFits.TryGetValue(id,out var priorFit))
                {
                    var replacement=KeyFor(id,priorFit,Layout(),BakeLook(id,priorFit));
                    if(job.Keys.Contains(replacement))SelectPrepared(id,replacement);
                }
                if(job.ReplaceWorn is {} prior&&job.Selection is {} updated&&
                   wornPlans.GetValueOrDefault(id)==prior&&preparedActive.Contains(id)&&
                   preparedFits.TryGetValue(id,out var stillWorn)&&updated==KeyFor(id,stillWorn,Layout(),BakeLook(id,stillWorn)))
                {
                    SelectPrepared(id,updated);
                    if(liveKeys.ContainsKey(id))liveKeys[id]=updated;
                }
                if(job.Standalone&&job.Selection!=null)
                {
                    standaloneKeys[id]=job.Selection;
                    if(!liveKeys.ContainsKey(id)&&job.LegacyKey==null)SelectPrepared(id,job.Selection);
                }
            }
            preparationStatus=$"Saved: {job.Keys.Count} configurations, {update.Options} new options, {update.Files} new files.";
            preparation=null;job.Stop.Dispose();
        }
        catch(AppearancePreparingException){job.Next=Environment.TickCount64+250;}
        catch(Exception ex)
        {
            CancelPreparation();
            preparationStatus=failedPreparation="Preparation failed. "+ex.GetBaseException().Message;
            log.Warning(ex,"Could not prepare permanent appearance options");
        }
    }

    private void ReleaseAppearance(string context)
    {
        if(context!="Aetherloom.Live"){ReleaseWardrobe(context);return;}
        var id=wardrobeLivePresetSource;
        ReleaseWardrobe(context);
        if(id!=Guid.Empty)LeavePrepared(id);
    }
    private void DetachAppearance()
    {
        var id=wardrobeLivePresetSource;
        ReleaseWardrobe("Aetherloom.Live");
        liveKeys.Remove(id);liveGear.Remove(id);
    }

    private (Guid Id,AppearanceBook Book,bool Enabled)? lastTattoo;
    private bool LegacyTattooEnabled=>objects.LocalPlayer is {} player&&(player.Customize[12]&0x80)!=0;
    private bool LocalLegacyTattoo(Guid id)
    {
        if(!LegacyTattooEnabled)return false;
        var local=pi.GetIpcSubscriber<int,(bool,bool,(Guid,string))>("Penumbra.GetCollectionForObject.V5").InvokeFunc(0);
        return local.Item1&&local.Item3.Item1==id;
    }
    private void FollowLegacyTattoo(Guid id,AppearanceBook book)
    {
        if(objects.LocalPlayer==null||book.LegacySkins.Count==0||body==null||preparation!=null)return;
        var enabled=LegacyTattooEnabled;
        if(lastTattoo==(id,book,enabled))return;
        if(ReadSettings(id,body) is not {Enabled:true,Temporary:false} settings||
            settings.Options.GetValueOrDefault(AppearanceBook.BaseGroup)?.FirstOrDefault()!=AppearanceBook.PreparedBase||
            settings.Options.GetValueOrDefault("Skin")?.FirstOrDefault() is not {} skin)return;
        var next=book.SkinFor(skin,enabled);
        if(next!=skin)
        {
            Check(pi.GetIpcSubscriber<Guid,string,string,string,string,int>("Penumbra.TrySetModSetting.V5")
                .InvokeFunc(id,body,"","Skin",next));
            RedrawCollection(id);
        }
        lastTattoo=(id,book,enabled);
    }

    private bool SelectPrepared(Guid id,string key)
    {
        var book=Book(id)??throw new InvalidOperationException("Save the appearance first.");
        var marked=LocalLegacyTattoo(id);
        var choices=book.Selection(key,marked);
        if(choices.Length!=AppearanceBook.Groups.Length)throw new InvalidDataException("Rebuild the prepared mod.");
        var restored=book.Requests.TryGetValue(key,out var request)?WardrobePreset(id,request):null;
        var dir=body!;
        var previous=ReadSettings(id,dir);
        if(previous is {Temporary:true})throw new InvalidOperationException("Another temporary selection is controlling the generated mod.");
        var wasPrepared=preparedActive.Contains(id);
        var changed=false;
        var changes=new Stack<Action>();
        var select=pi.GetIpcSubscriber<Guid,string,string,string,string,int>("Penumbra.TrySetModSetting.V5");
        var priority=pi.GetIpcSubscriber<Guid,string,string,int,int>("Penumbra.TrySetModPriority.V5");
        try
        {
            foreach(var (group,old,option) in book.Changes(key,previous?.Options,marked).ToArray())
            {
                Check(select.InvokeFunc(id,dir,"",group,option));
                changes.Push(()=>Check(select.InvokeFunc(id,dir,"",group,old)));
                changed=true;
            }
            if(previous?.Options.GetValueOrDefault(AppearanceBook.BaseGroup)?.FirstOrDefault()!=AppearanceBook.PreparedBase)
            {
                Check(select.InvokeFunc(id,dir,"",AppearanceBook.BaseGroup,AppearanceBook.PreparedBase));
                changes.Push(()=>Check(select.InvokeFunc(id,dir,"",AppearanceBook.BaseGroup,AppearanceBook.OriginalBase)));
                changed=true;
            }
            if(previous==null)
            {
                Check(priority.InvokeFunc(id,dir,"",-3));
                changes.Push(()=>Check(priority.InvokeFunc(id,dir,"",previous?.Priority??0)));
                changed=true;
            }
            if(previous is not {Enabled:true})
            {
                SetMod(id,dir,true);
                changes.Push(()=>SetMod(id,dir,false));
                changed=true;
            }
            var verified=ReadSettings(id,dir);
            if(verified is not {Enabled:true} actual||
                actual.Options.GetValueOrDefault(AppearanceBook.BaseGroup)?.FirstOrDefault()!=AppearanceBook.PreparedBase||
                AppearanceBook.Groups.Where((g,i)=>
                (actual.Options.GetValueOrDefault(g)?.FirstOrDefault()??"Off")!=choices[i]).Any())
                throw new InvalidOperationException("Penumbra did not accept the prepared settings.");
            if(LegacySettings(id) is {Enabled:true} legacy)
            {
                if(legacy.Temporary)throw new InvalidOperationException("Release the temporary legacy appearance first.");
                var old=AppearanceBook.Folder(id);
                SetMod(id,old,false);
                changes.Push(()=>SetMod(id,old,true));
                if(ReadSettings(id,old) is {Enabled:true})throw new IOException("Legacy appearance is still enabled.");
                changed=true;
            }
            // Retire the old temporary layers only once the replacement is ready.
            if(!preparedActive.Contains(id)||appearanceCollections.Contains(id)||bodyActive.ContainsKey(id)||active.ContainsKey(id))
            {
                RemoveAppearance(id);appearancePublished.Remove(id);appearanceVersions.Remove(id);
                preparedActive.Add(id);
                appearanceJobs.Remove(id);waitingForAppearance.Remove(id);Remove(id);
                changed=true;
            }
        }
        catch
        {
            if(!wasPrepared)preparedActive.Remove(id);
            while(changes.TryPop(out var undo))Recover(undo);
            if(previous==null||previous.Value.Inherited)
                Recover(()=>Check(pi.GetIpcSubscriber<Guid,string,string,bool,int>("Penumbra.TryInheritMod.V5").InvokeFunc(id,dir,"",true)));
            throw;
        }
        wornPlans[id]=key;
        lastTattoo=(id,book,marked);
        preparedFits.Remove(id);
        if(restored!=null)preparedFits[id]=restored;
        if(changed){fits.RefreshLayers();RedrawCollection(id);}
        return changed;
    }

    private void LeavePrepared(Guid id)
    {
        liveKeys.Remove(id);liveGear.Remove(id);
        if(!preparedActive.Contains(id)||unloading)return;
        if(standaloneKeys.TryGetValue(id,out var key)&&profiles.Presets.Assignments.GetValueOrDefault(id)!=null)
        {SelectPrepared(id,key);return;}
        if(body!=null&&ReadSettings(id,body) is {Enabled:true} current)
        {
            var select=pi.GetIpcSubscriber<Guid,string,string,string,string,int>("Penumbra.TrySetModSetting.V5");
            Check(select.InvokeFunc(id,body,"",AppearanceBook.BaseGroup,AppearanceBook.OriginalBase));
            foreach(var group in AppearanceBook.Groups)
                if((current.Options.GetValueOrDefault(group)?.FirstOrDefault()??"Off")!="Off")
                    Check(select.InvokeFunc(id,body,"",group,"Off"));
        }
        wornPlans.Remove(id);preparedFits.Remove(id);preparedActive.Remove(id);nextPoll=0;RedrawCollection(id);
    }
}
