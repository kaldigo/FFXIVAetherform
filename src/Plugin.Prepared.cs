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
        internal string? Selection;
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
            if(request=="cancel")CancelPreparation();
            else if(request!="status")
            {
                if(preparation!=null)throw new InvalidOperationException("An appearance save is already running.");
                using var json=JsonDocument.Parse(request);
                var states=json.RootElement.GetProperty("states").Deserialize<Dictionary<string,string>[]>()??[];
                if(states.Length>4096||states.Any(s=>s==null||s.Any(p=>p.Value==null)))throw new InvalidDataException("Invalid appearance list.");
                StartPreparation(WardrobeSource(),states,json.RootElement.GetProperty("dry").GetBoolean(),false);
            }
            return JsonSerializer.Serialize(new {busy=preparation!=null,message=preparationStatus});
        }
        catch(Exception ex){return JsonSerializer.Serialize(new {busy=false,message=ex.Message});}
    }

    private void StartPreparation(Guid source,Dictionary<string,string>[] states,bool dry,bool standalone)
    {
        if(preparation!=null)return;
        if(states.Any(s=>s.ContainsKey("customise:preset")))RefreshCustomise();
        if(body==null||bodyCatalog==null||appearance==null||bank==null)
            throw new InvalidOperationException("Wait for Aetherform body and appearance resources.");
        if(states.Length==0){preparationStatus="No appearance settings to prepare.";return;}
        var root=ModRoot();
        Book(source);
        var job=new Preparation(source,root,states,dry,standalone);
        var token=job.Stop.Token;
        job.Revision=NativeWardrobeRevision+bodyDataRevision+inputRevision;
        job.Starting=background.Track(Task.Run(()=>new AppearanceBook.Builder(Path.Combine(root,AppearanceBook.Folder(source)),token),token));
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

    private string KeyFor(Guid id,AetherPreset preset,string layout)
        =>AppearanceBook.Hash(JsonSerializer.Serialize(new {layout,bodyDataRevision,version=typeof(Plugin).Assembly.GetName().Version?.ToString(),
            body=preset.Body.OrderBy(p=>p.Key,StringComparer.Ordinal),shape=preset.Shapes.OrderBy(p=>p.Key,StringComparer.Ordinal),
            preset.Physics,preset.Nails,overlays=preset.Overlays.OrderBy(p=>p.Key,StringComparer.Ordinal),preset.OverlayOrder,preset.HighlightTips,
            morph=preset.Customise?.Revision,global=profiles.Presets.Miqote,collection=id}));

    private AppearanceBook? Book(Guid id)
    {
        var root=ModRoot();
        if(preparedRoot!=root){preparedRoot=root;preparedBooks.Clear();preparedActive.Clear();standaloneKeys.Clear();liveKeys.Clear();liveGear.Clear();}
        if(preparedBooks.TryGetValue(id,out var found))return found;
        var dir=Path.Combine(root,AppearanceBook.Folder(id));
        if(!File.Exists(Path.Combine(dir,"prepared-v1.json")))return null;
        var book=AppearanceBook.Read(dir);
        preparedBooks[id]=book;
        if(book.Standalone is {} saved&&book.Plans.ContainsKey(saved))standaloneKeys[id]=saved;
        if(pi.GetIpcSubscriber<Dictionary<string,string>>("Penumbra.GetModList").InvokeFunc().ContainsKey(AppearanceBook.Folder(id))
            &&ReadSettings(id,AppearanceBook.Folder(id)) is {Enabled:true})preparedActive.Add(id);
        return book;
    }

    // Resolve inputs without removing the live overlay. Never use generated
    // output as the source of its own next generation.
    private string CleanInput(Guid source,string game,string resolved)
    {
        var prior=preparedBooks.GetValueOrDefault(source);
        if(appearancePublished.TryGetValue(source,out var old)&&old.TryGetValue(game,out var mapped)
            &&string.Equals(mapped,resolved,StringComparison.OrdinalIgnoreCase))return game;
        if(Path.IsPathFullyQualified(resolved)&&Path.GetFullPath(resolved).StartsWith(
            Path.Combine(preparedRoot,AppearanceBook.Folder(source))+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))
            return prior?.Inputs.GetValueOrDefault(game)??game;
        return resolved;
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
        job.Next=Environment.TickCount64+100;
        try
        {
            if(Environment.TickCount64-job.Started>3600000)throw new TimeoutException("Appearance preparation timed out.");
            if(job.Checking is {IsCompleted:false}||job.Starting is {IsCompleted:false}||job.Writing is {IsCompleted:false}||job.Publishing is {IsCompleted:false})return;
            job.Builder??=job.Starting!.GetAwaiter().GetResult();
            var builder=job.Builder;
            if(job.Writing!=null){job.Writing.GetAwaiter().GetResult();job.Writing=null;job.Index++;}
            if(job.Root!=ModRoot()||(!job.Standalone&&job.Source!=WardrobeSource())||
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
                var key=KeyFor(id,preset,layout);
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
                var paths=resolved.Paths(folder);
                ActivateLayout(resolved,layout);
                foreach(var pair in generated)paths[pair.Key]=pair.Value;
                foreach(var pair in NailMaterials.Files(folder,catalogue,preset))paths[pair.Key]=Path.Combine(folder,pair.Value!.GetValue<string>());
                var native=NativeWardrobeFiles(id,preset,paths,builder.Book.Inputs);
                var metadata=resolved.Data["Manipulations"]!.DeepClone().AsArray();
                var cache=MorphCache;
                job.Selection=key;
                job.Keys.Add(key);
                job.Writing=background.Track(Task.Run(()=>
                {
                    var files=CustomiseMorphStore.ApplyForLayout(cache,paths,preset.Customise,
                        path=>{token.ThrowIfCancellationRequested();return ReadGameFile(path)??throw new FileNotFoundException(path);},layout);
                    foreach(var pair in native)files[pair.Key]=pair.Value;
                    builder.Add(key,files,metadata,paths.Values.Concat(builder.Book.Inputs.Values));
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
                if(job.Standalone)builder.Book.Standalone=job.Selection;
                preparationStatus="Validating prepared appearance files…";
                job.Publishing=background.Track(Task.Run(()=>builder.Stage(job.Dry),token));return;
            }
            using var update=job.Publishing.GetAwaiter().GetResult();
            {
                var directory=AppearanceBook.Folder(id);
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
                preparedBooks[id]=update.Book;
                if(update.Stage!=null)preparedGeneration++;
                if(liveKeys.ContainsKey(id)&&wardrobeLivePresetSource==id&&wardrobeNativeState is {} current)
                {
                    var live=WardrobePreset(id,current);
                    var activeKey=KeyFor(id,live,Layout(current));
                    if(job.Keys.Contains(activeKey))
                    {
                        SelectPrepared(id,activeKey);
                        liveKeys[id]=activeKey;
                        wardrobeLivePreset=live.Copy();
                    }
                }
                if(job.Standalone&&job.Selection!=null)
                {
                    standaloneKeys[id]=job.Selection;
                    if(!liveKeys.ContainsKey(id))SelectPrepared(id,job.Selection);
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

    private bool SelectPrepared(Guid id,string key)
    {
        var book=Book(id)??throw new InvalidOperationException("Save the appearance first.");
        var choices=book.Plans[key];
        if(choices.Length!=AppearanceBook.Groups.Length)throw new InvalidDataException("Rebuild the prepared mod.");
        var dir=AppearanceBook.Folder(id);
        var previous=ReadSettings(id,dir);
        if(previous is {Temporary:true})throw new InvalidOperationException("Another temporary selection is controlling the generated mod.");
        var wasPrepared=preparedActive.Contains(id);
        var changed=false;
        var changes=new Stack<Action>();
        var select=pi.GetIpcSubscriber<Guid,string,string,string,string,int>("Penumbra.TrySetModSetting.V5");
        var priority=pi.GetIpcSubscriber<Guid,string,string,int,int>("Penumbra.TrySetModPriority.V5");
        try
        {
            foreach(var (group,old,option) in book.Changes(key,previous?.Options).ToArray())
            {
                Check(select.InvokeFunc(id,dir,"",group,option));
                changes.Push(()=>Check(select.InvokeFunc(id,dir,"",group,old)));
                changed=true;
            }
            if(previous==null||previous.Value.Priority==0&&!previous.Value.Enabled)
            {
                Check(priority.InvokeFunc(id,dir,"",int.MaxValue-512));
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
            if(verified is not {Enabled:true} actual||AppearanceBook.Groups.Where((g,i)=>
                (actual.Options.GetValueOrDefault(g)?.FirstOrDefault()??"Off")!=choices[i]).Any())
                throw new InvalidOperationException("Penumbra did not accept the prepared settings.");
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
        if(changed)RedrawCollection(id);
        return changed;
    }

    private void LeavePrepared(Guid id)
    {
        liveKeys.Remove(id);liveGear.Remove(id);
        if(!preparedActive.Contains(id)||unloading)return;
        if(standaloneKeys.TryGetValue(id,out var key)&&profiles.Presets.Assignments.GetValueOrDefault(id)!=null)
        {SelectPrepared(id,key);return;}
        SetMod(id,AppearanceBook.Folder(id),false);
        preparedActive.Remove(id);nextPoll=0;RedrawCollection(id);
    }
}
