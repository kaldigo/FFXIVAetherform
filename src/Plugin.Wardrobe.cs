using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Aetherform.Geometry;

namespace Aetherform;

public sealed partial class Plugin
{
    private sealed record WardrobeControl(string Key,string Label,string Group,string Kind,string Value,string[] Choices,bool Enabled=true,int Race=0,Dictionary<string,string>? ChoiceLabels=null,string? Section=null);
    private sealed record WardrobeContext(Guid Collection,bool Preview,string Revision,long Seen);
    private readonly Dictionary<string,WardrobeContext> wardrobeContexts=[];
    private readonly Dictionary<string,string> wardrobeErrors=[];
    private WardrobePreviewLedger? wardrobePreviews;
    // Only rewrite temporary settings we installed ourselves. Preserve all
    // other gear options and never alter the source collection for a preview.
    private readonly Dictionary<string,(int Priority,Dictionary<string,List<string>> Options)> liveLayers=[];
    private bool? SwitchWardrobeLayer(Guid collection,string dir,string size)
    {
        if(collection!=wardrobeLivePresetSource||!liveLayers.TryGetValue(dir,out var row))return null;
        if(row.Options[RefitModLayout.Sizes].FirstOrDefault()==size)return false;
        var updated=new Dictionary<string,List<string>>(row.Options){[RefitModLayout.Sizes]=[size]};
        SetWardrobeMod(collection,dir,true,row.Priority,updated);
        liveLayers[dir]=(row.Priority,updated);
        return true;
    }
    private const int WardrobeLock=-414276;
    private const string WardrobeTag="Aetherform wardrobe ";
    private long wardrobeCatalogueAt;
    private Dictionary<string,JsonObject> wardrobeMods=[];
    private Dictionary<string,string[]> wardrobePaths=[];
    private string wardrobeRevision="";
    private WardrobeMetadataIndex wardrobeMetadata=new();
    private void ClearLiveState()
    {
        liveLayers.Clear();wardrobeLivePreset=null;wardrobeLivePresetSource=Guid.Empty;
        wardrobeNativeState=null;wardrobeNativeFiles=[];wardrobeNativeBody=[];wardrobeNativeGlobals="";
    }
    private void ResetWardrobe()
    {
        CancelPreparation();wornPlans.Clear();migratedSources.Clear();preparedFits.Clear();pendingStandalone.Clear();pendingLive.Clear();preparedBooks.Clear();preparedActive.Clear();liveKeys.Clear();liveGear.Clear();standaloneKeys.Clear();
        ClearLiveState();
        wardrobeContexts.Clear();wardrobeErrors.Clear();previewPlan=null;
        wardrobeSession=Guid.NewGuid().ToString("N");
        nativeJobs.Clear();wardrobeScan=null;wardrobeMetadata=new();
        wardrobeCatalogueAt=0;wardrobeRevision="";wardrobePaths=[];wardrobeMods=[];
    }
    private Task<(Dictionary<string,JsonObject> Mods,Dictionary<string,string[]> Paths,string Revision)>? wardrobeScan;
    private void RegisterWardrobe()
    {
        try{wardrobePreviews=new(Path.Combine(pi.GetPluginConfigDirectory(),"wardrobe-preview-collections.json"));}
        catch(Exception ex){log.Warning(ex,"Could not open the preview cleanup journal; new preview collections are disabled.");}
        pi.GetIpcProvider<string,string>(PrepareEndpoint).RegisterFunc(PreparationRequest);
        pi.GetIpcProvider<string,uint,string>("Aetherform.GetWardrobeOptions.V1").RegisterFunc(WardrobeOptions);
        pi.GetIpcProvider<string,int,string,string,string>("Aetherform.ApplyWardrobeContext.V1").RegisterFunc(ApplyWardrobe);
        pi.GetIpcProvider<string,object?>("Aetherform.ReleaseWardrobeContext.V1").RegisterAction(ReleaseAppearance);
        pi.GetIpcProvider<object?>("Aetherform.DetachAppearance.V1").RegisterAction(DetachAppearance);
        pi.GetIpcProvider<string>("Aetherform.GetAppearanceCapabilities.V1").RegisterFunc(AppearanceCapabilities);
        pi.GetIpcProvider<string,string>("Aetherform.GetAppearanceOverlayCatalogue.V1").RegisterFunc(WardrobeOverlayCatalogue);
        pi.GetIpcProvider<string>("Aetherform.GetAppearanceGlobals.V1").RegisterFunc(AppearanceGlobals);
        pi.GetIpcProvider<string>("Aetherform.GetGeometryMorphCatalogue.V1").RegisterFunc(GeometryMorphCatalogue);
        pi.GetIpcProvider<string,string,string>("Aetherform.ApplyAppearanceGlobals.V1").RegisterFunc(ApplyAppearanceGlobals);
    }
    private void DisposeWardrobe()
    {
        foreach(var context in wardrobeContexts.Keys.ToArray())ReleaseWardrobe(context);
        Recover(CleanupWardrobePreviews);
        Recover(()=>pi.GetIpcProvider<object?>("Aetherform.DetachAppearance.V1").UnregisterAction());
        Recover(()=>pi.GetIpcProvider<string,string>(PrepareEndpoint).UnregisterFunc());
        Recover(()=>pi.GetIpcProvider<string,uint,string>("Aetherform.GetWardrobeOptions.V1").UnregisterFunc());
        Recover(()=>pi.GetIpcProvider<string,int,string,string,string>("Aetherform.ApplyWardrobeContext.V1").UnregisterFunc());
        Recover(()=>pi.GetIpcProvider<string,object?>("Aetherform.ReleaseWardrobeContext.V1").UnregisterAction());
        Recover(()=>pi.GetIpcProvider<string>("Aetherform.GetAppearanceCapabilities.V1").UnregisterFunc());
        Recover(()=>pi.GetIpcProvider<string,string>("Aetherform.GetAppearanceOverlayCatalogue.V1").UnregisterFunc());
        Recover(()=>pi.GetIpcProvider<string>("Aetherform.GetAppearanceGlobals.V1").UnregisterFunc());
        Recover(()=>pi.GetIpcProvider<string>("Aetherform.GetGeometryMorphCatalogue.V1").UnregisterFunc());
        Recover(()=>pi.GetIpcProvider<string,string,string>("Aetherform.ApplyAppearanceGlobals.V1").UnregisterFunc());
    }
    private void CleanupWardrobePreviews()
    {
        foreach(var key in wardrobeContexts.Where(p=>!p.Value.Preview&&p.Value.Revision=="").Select(p=>p.Key).ToArray())ReleaseWardrobe(key);
        if(wardrobePreviews==null || !pi.GetIpcSubscriber<Guid,int>("Penumbra.DeleteTemporaryCollection.V5").HasFunction)return;
        foreach(var key in wardrobeContexts.Where(p=>p.Value.Preview&&Environment.TickCount64-p.Value.Seen>8000).Select(p=>p.Key).ToArray())ReleaseWardrobe(key);
        var active=wardrobeContexts.Values.Where(c=>c.Preview).Select(c=>c.Collection).ToHashSet();
        foreach(var id in wardrobePreviews.Owned.Where(id=>!active.Contains(id)))
            try{DeleteWardrobeCollection(id);}
            catch(Exception ex){log.Debug(ex,"Temporary preview collection {Collection} remains journalled for cleanup retry",id);}
    }
    private Guid WardrobeSource()
    {
        var (valid,_,source)=pi.GetIpcSubscriber<int,(bool,bool,(Guid,string))>("Penumbra.GetCollectionForObject.V5").InvokeFunc(0);
        if(!valid || source.Item1==Guid.Empty)throw new InvalidDataException("The player's Penumbra collection is unavailable.");
        return source.Item1;
    }
    private AetherPreset WardrobePreset(Guid collection,Dictionary<string,string> state)
    {
        if(bodyCatalog==null || body==null)throw new InvalidDataException("Aetherform body settings are not ready.");
        var preset=profiles.Presets.Assignments.GetValueOrDefault(collection) is {} id && profiles.Presets.Items.TryGetValue(id,out var existing)?existing.Copy():new AetherPreset{Id=Guid.Empty};
        // Source collection settings, including temporary selections, are authoritative.
        var current=ReadWardrobeMod(collection,body!);
        foreach(var group in bodyCatalog.Groups)
            if(!current.Options.ContainsKey(AppearanceBook.BaseGroup)&&current.Options.TryGetValue(group.Name,out var choices))preset.Body[group.Name]=choices.ToList();
        preset.Body=bodyCatalog.Migrate(preset.Body).Choices;BodySelection.Unify(bodyCatalog,preset.Body);
        string Pick(string key,string fallback)=>state.GetValueOrDefault(key,fallback);
        foreach(string part in new[]{"Chest","Legs","Hands","Feet"})
            if(state.TryGetValue("part:"+part,out var option))BodySelection.Set(bodyCatalog,preset.Body,part,option);
        if(state.TryGetValue("bodyhair",out var hair))
            foreach(var group in bodyCatalog.Groups.Where(g=>g.Name.Contains("Pubes",StringComparison.OrdinalIgnoreCase)))
                if(group==HairGroup(state))preset.Body[group.Name]=[group.Options.Contains(hair)?hair:"Shaven"];
        foreach(var group in bodyCatalog.Groups)
        {
            if(state.TryGetValue("body:"+group.Name,out var choice))
            {if(!group.Options.Contains(choice))throw new InvalidDataException("Unknown Aetherform choice: "+group.Name);preset.Body[group.Name]=[choice];}
            foreach(var option in group.Options)
                if(state.TryGetValue("flag:"+group.Name+":"+option,out var enabled))
                {preset.Body[group.Name].Remove(option);if(enabled=="true")preset.Body[group.Name].Add(option);}
        }
        foreach(bool fingers in new[]{true,false})
        {
            string key=fingers?"fingers":"toes",prefix=fingers?"Fingernail Options":"Toenail Options";
            if(state.TryGetValue("paint:"+key,out var enabled))
                foreach(var group in bodyCatalog.Groups.Where(g=>g.Name.StartsWith(prefix,StringComparison.Ordinal)))
                {preset.Body[group.Name].Remove("Painted Nails");if(enabled=="true")preset.Body[group.Name].Add("Painted Nails");}
        }
        preset.Nails.Finger1=Pick("nail:Finger1",preset.Nails.Finger1);preset.Nails.Finger2=Pick("nail:Finger2",preset.Nails.Finger2);
        preset.Nails.Toe1=Pick("nail:Toe1",preset.Nails.Toe1);preset.Nails.Toe2=Pick("nail:Toe2",preset.Nails.Toe2);
        foreach(var color in new[]{preset.Nails.Finger1,preset.Nails.Finger2,preset.Nails.Toe1,preset.Nails.Toe2})
            if(!System.Text.RegularExpressions.Regex.IsMatch(color,"^#[0-9a-fA-F]{6}$"))throw new InvalidDataException("Invalid nail colour.");
        if(appearance==null&&WardrobeAppearance.HasChoices(state))throw new InvalidDataException("Aetherform appearance assets are still loading.");
        WardrobeAppearance.Apply(preset,state,appearance?.Manifest.Overlays??[]);
        foreach(var pair in state.Where(p=>p.Key.StartsWith("shape:",StringComparison.Ordinal)))preset.Shapes[pair.Key]=pair.Value;
        if(bank!=null)
        {
            if(!bank.Valid(preset.Physics))preset.Physics=bank.Defaults;
            foreach(int i in new[]{7,8})
                if(state.TryGetValue("shape:motion:"+i,out var pick)&&Array.IndexOf(bank.Index.Areas[i].Values,pick) is int index&&index>=0)preset.Physics[i]=index;
        }
        ApplyWardrobeMorph(preset,state);
        return preset;
    }
    private void ScanWardrobeMods()
    {
        if(wardrobeScan is {IsCompleted:true} ready)
        {
            wardrobeScan=null;
            try{var next=ready.GetAwaiter().GetResult();wardrobeMods=next.Mods;wardrobePaths=next.Paths;wardrobeRevision=next.Revision;}
            catch(Exception ex){wardrobeCatalogueAt=Environment.TickCount64+2000;log.Debug(ex,"Could not refresh wardrobe refit metadata");}
        }
        if(wardrobeScan!=null || Environment.TickCount64<wardrobeCatalogueAt)return;
        wardrobeCatalogueAt=Environment.TickCount64+10000;
        string root=ModRoot();
        var installed=pi.GetIpcSubscriber<Dictionary<string,string>>("Penumbra.GetModList").InvokeFunc().Keys.ToArray();
        var index=wardrobeMetadata;
        var token=downloadLifetime.Token;
        wardrobeScan=background.Track(Task.Run(()=>index.Scan(root,installed,token,meta=>wardrobeSets.GetValue(meta,IndexSets)),token));
    }
    private readonly System.Runtime.CompilerServices.ConditionalWeakTable<JsonObject,HashSet<uint>> wardrobeSets=new();
    private static HashSet<uint> IndexSets(JsonObject meta)
    {
        var ids=new HashSet<uint>();
        void PathId(string text)
        {
            const string prefix="chara/equipment/e";
            if(text.StartsWith(prefix,StringComparison.OrdinalIgnoreCase)&&text.Length>prefix.Length+4&&
                text[prefix.Length+4]=='/'&&uint.TryParse(text.AsSpan(prefix.Length,4),out var id))ids.Add(id);
        }
        void Visit(JsonNode? node)
        {
            if(node is JsonObject obj)foreach(var p in obj){PathId(p.Key);Visit(p.Value);}
            else if(node is JsonArray array)foreach(var child in array)Visit(child);
            else if(node is JsonValue value&&value.TryGetValue<string>(out var path))PathId(path);
        }
        Visit(meta);
        return ids;
    }
    private bool WardrobeItem(JsonObject meta,uint item)
    {
        if(!gameData.GetExcelSheet<Lumina.Excel.Sheets.Item>().TryGetRow(item,out var row))return false;
        uint model=(uint)(row.ModelMain&0xffff);if(model==0)return false;
        return wardrobeSets.GetValue(meta,IndexSets).Contains(model);
    }
    private string ControlId(JsonObject meta,string directory,string group,string? option=null)
    {
        string original=meta["AetherformSource"]?.GetValue<string>()??meta["FamilySourceDirectory"]?.GetValue<string>()??directory;
        var origin=wardrobeMods.GetValueOrDefault(original)??meta;
        string identity=origin["Identifier"]?.ToJsonString()??original;
        return WardrobeContract.SettingKey(identity,group,option);
    }
    private string WardrobeOptions(string json,uint item)
    {
        try
        {
            ScanWardrobeMods();
            var state=JsonSerializer.Deserialize<Dictionary<string,string>>(json)??[];var controls=new List<WardrobeControl>();
            if(item!=0)
            {
                var matches=wardrobeMods.Where(p=>WardrobeItem(p.Value,item)).ToArray();
                foreach(var (directory,meta) in matches)
                {
                    string original=meta["AetherformSource"]?.GetValue<string>()??meta["FamilySourceDirectory"]?.GetValue<string>()??directory;
                    string identity=(wardrobeMods.GetValueOrDefault(original)??meta)["Identifier"]?.ToJsonString()??original;
                    controls.AddRange(WardrobeContract.Controls(meta,identity).Select(c=>new WardrobeControl(c.Key,c.Label,"Gear configuration",c.Kind,c.Value,c.Choices)));
                }
                bool ready=false;
                if(matches.Length>0&&bodyCatalog!=null&&body!=null)
                {
                    Guid source=WardrobeSource();var selected=WardrobePreset(source,state);string root=pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc();
                    var selectedFit=SelectedFit(selected,Layout(state),state);
                    var shape=fits.WardrobeShape(root,body,source,selected.Body,selected.Customise,selectedFit);
                    ready=selectedFit!=null&&matches.Where(p=>p.Value["AetherformLayoutVersion"]?.GetValue<int>()==RefitModLayout.Version).Any(p=>
                        RefitModLayout.SizeGroup(p.Value)["Options"]!.AsArray().OfType<JsonObject>().Any(o=>o["Name"]?.GetValue<string>()==shape.Size&&o["AetherformShape"]?.GetValue<string>()==shape.Shape&&o["Files"] is JsonObject files&&files.Count>0&&files.All(f=>File.Exists(Path.Combine(root,p.Key,f.Value!.GetValue<string>())))));
                }
                string status=ready?"Existing refit ready.":controls.Count>0?"Refit pending - settings can be saved.":wardrobeMods.Count==0&&wardrobeScan!=null?"Discovering refit settings...":"No additional settings for this item.";
                return JsonSerializer.Serialize(new{Revision=wardrobeRevision,Status=status,RefitReady=ready,Settings=controls.DistinctBy(c=>c.Key)});
            }
            Guid collection=WardrobeSource();
            if(bodyCatalog==null||body==null)
            {
                NativeWardrobeControls(controls,NativeWardrobePreset(collection,state),collection);
                return JsonSerializer.Serialize(new{Revision=wardrobeRevision+"|"+NativeWardrobeRevision,Status=appearance!=null?"Native appearance settings supplied by Aetherform. Body settings are not ready.":"Aetherform appearance assets are still loading.",Settings=controls});
            }
            var preset=WardrobePreset(collection,state);
            var hair=HairGroup(state);
            if(hair!=null)controls.Add(new("bodyhair","Body hair","Body detail","Choice",preset.Body[hair.Name].FirstOrDefault()??"Shaven",hair.Options));
            var nails=BodySelection.Options(bodyCatalog,"Hands");if(nails.Length>0)controls.Add(new("part:Hands","Nail shape","Nails","Choice",BodySelection.Pick(preset.Body,"Hands"),nails));
            foreach(bool fingers in new[]{true,false})
            {
                string key=fingers?"fingers":"toes",prefix=fingers?"Fingernail Options":"Toenail Options",label=fingers?"fingernails":"toenails";
                var groups=bodyCatalog.Groups.Where(g=>g.Name.StartsWith(prefix,StringComparison.Ordinal)).ToArray();
                if(groups.Length>0)controls.Add(new("paint:"+key,"Paint "+label,"Nails","Toggle",groups.All(g=>preset.Body[g.Name].Contains("Painted Nails"))?"true":"false",[]));
            }
            foreach(var (key,label,value) in new[]{("Finger1","Fingernails · Colour 1",preset.Nails.Finger1),("Finger2","Fingernails · Colour 2",preset.Nails.Finger2),("Toe1","Toenails · Colour 1",preset.Nails.Toe1),("Toe2","Toenails · Colour 2",preset.Nails.Toe2)})controls.Add(new("nail:"+key,label,"Nails","Color",value,[]));
            ShapeControls(controls,preset,Layout(state),state);
            NativeWardrobeControls(controls,preset,collection);
            if(!customiseLoaded)RefreshCustomise();
            var morphLabels=customiseChoices.ToDictionary(c=>c.Id,c=>c.Name);morphLabels["none"]="None";
            if(preset.Customise is {} savedMorph)morphLabels.TryAdd(savedMorph.SourceId,savedMorph.Name+" (saved)");
            controls.Add(new("customise:preset","Customise+ preset","Integrations","Choice",preset.Customise?.SourceId??"none",morphLabels.Keys.ToArray(),ChoiceLabels:morphLabels));
            return JsonSerializer.Serialize(new{Revision=wardrobeRevision+"|"+NativeWardrobeRevision+"|"+Layout(state)+"|"+shapes.Status,Status="Aetherform V4. "+shapes.Status,Settings=controls});
        }
        catch(Exception ex){return JsonSerializer.Serialize(new{Status=ex.Message,Settings=Array.Empty<WardrobeControl>()});}
    }
    // Reuse only the file plan. Every new actor gets its own isolated collection.
    private (string Key,long Until,WardrobePreviewMods.Redirect[] Rows)? previewPlan;
    private string ApplyWardrobe(string context,int actor,string json,string gearJson)
    {
        try
        {
            if(!WardrobeContract.ValidContext(context,actor))
                throw new InvalidDataException("Unsupported wardrobe actor. Update Aetherloom testing to use an owned character instead of a portrait actor.");
            if(context=="Aetherloom.Preview" && (objects[actor] is not {} previewActor || !WardrobeContract.PreviewIdentity(previewActor.Name.TextValue)))
                throw new InvalidDataException("Refusing a preview context for a character not owned by Aetherloom.");
            var state=JsonSerializer.Deserialize<Dictionary<string,string>>(json)??[];
            var gear=JsonSerializer.Deserialize<Dictionary<uint,Dictionary<string,string>>>(gearJson)??[];
            if(WardrobeAppearance.HasChoices(state)&&appearance==null)throw new InvalidDataException("Aetherform appearance assets are still loading.");
            if(state.Keys.All(k=>k is "$race" or "$gender" or "$clan") && gear.Count==0 && context.EndsWith("Live",StringComparison.Ordinal)){ReleaseWardrobe(context);LeavePrepared(WardrobeSource());return "";}
            Guid source=WardrobeSource();ScanWardrobeMods();
            var (code,sourceSettings)=WardrobeContract.EffectiveSettings(source,pi.GetIpcSubscriber<Guid,bool,bool,int,(int,Dictionary<string,(bool Enabled,int Priority,Dictionary<string,List<string>> Options,bool Inherited,bool Temporary)>?)>("Penumbra.GetAllModSettings").InvokeFunc);
            Check(code);if(sourceSettings==null)throw new InvalidDataException("Penumbra settings are unavailable.");
            string snapshot=JsonSerializer.Serialize(sourceSettings.Where(p=>p.Value.Enabled).OrderBy(p=>p.Key).Select(p=>new{Mod=p.Key,p.Value.Priority,p.Value.Options}));
            string revision=preparedGeneration+"|"+Layout(state)+"|"+source+"|"+json+"|"+gearJson+"|"+LiveRevision(source)+"|"+Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(snapshot)));
            if(wardrobeContexts.TryGetValue(context,out var existing)&&existing.Revision==revision)
            {
                if(existing.Preview)AssignPreviewCollection(existing.Collection,actor);
                wardrobeContexts[context]=existing with{Seen=Environment.TickCount64};
                wardrobeErrors.Remove(context);
                return "";
            }
            string root=pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc();
            bool preview=context.EndsWith("Preview",StringComparison.Ordinal);
            string planKey=root+"|"+revision+"|"+appearanceRevision+"|"+wardrobeLivePreset?.Revision;
            var replay=preview && previewPlan is {} prior && prior.Key==planKey && prior.Until>Environment.TickCount64?prior.Rows:null;
            bool overrides=WardrobeAppearance.RequiresBody(state)||gear.Count>0;
            AetherPreset? preset=null;ManagedBody.Resolved? bodyResources=null;var nailFiles=new Dictionary<string,string>();var files=new Dictionary<string,string>();string manipulations="";
            string? preparedKey=null;
            bool preparedPreview=false;
            if(preview&&replay==null&&body!=null&&bodyCatalog!=null&&Book(source) is {} snapshotBook
                &&(overrides||sourceSettings.TryGetValue(body,out var originalBody)&&originalBody.Enabled))
            {
                var candidate=WardrobePreset(source,state);
                var key=KeyFor(source,candidate,Layout(state),BakeLook(source,candidate,state,true));
                if(snapshotBook.Plans.ContainsKey(key))
                {
                    preset=candidate;
                    bodyResources=ManagedBody.Resolve(CachedCatalogue(Path.Combine(root,body)),preset.Body,BodyVariantCount);
                    ActivateLayout(bodyResources,Layout(state));
                    files=snapshotBook.Redirects(Path.Combine(root,body),key,LegacyTattooEnabled);
                    preparedPreview=true;
                }
            }
            if(!preview&&body!=null&&bodyCatalog!=null&&appearance!=null&&bank!=null&&
                (Book(source)!=null||WardrobeAppearance.RequiresBody(state))&&
                (overrides||sourceSettings.TryGetValue(body,out var configuredBody)&&configuredBody.Enabled))
            {
                preset=WardrobePreset(source,state);
                preparedKey=KeyFor(source,preset,Layout(state),BakeLook(source,preset,state));
                if(Book(source)?.Plans.ContainsKey(preparedKey)!=true)
                {
                    if(failedSource==source&&failedPreparation!=null)throw new InvalidOperationException(failedPreparation+" Save to retry.");
                    StartPreparation(source,[state],false,false);
                    throw new AppearancePreparingException();
                }
            }
            else if(!preparedPreview&&replay==null && bodyCatalog!=null && body!=null && (overrides || sourceSettings.TryGetValue(body,out var enabledBody)&&enabledBody.Enabled))
            {
                preset=WardrobePreset(source,state);string folder=Path.Combine(root,body);
                var catalogue=CachedCatalogue(folder);var resolved=ManagedBody.Resolve(catalogue,preset.Body,BodyVariantCount);bodyResources=resolved;files=resolved.Paths(folder);manipulations=resolved.Manipulations();
                {
                    if(Layout(state)=="")throw new InvalidDataException("No supported body for this character.");
                    var generated=ShapeFiles(preset,Layout(state))??throw new InvalidDataException("Preparing Aetherform. "+shapes.Status);
                    ActivateLayout(resolved,Layout(state));manipulations=resolved.Manipulations();
                    foreach(var pair in generated)files[pair.Key]=pair.Value;
                }
                // The generated surface pack also supplies undyed nail materials. Apply paint last.
                foreach(var pair in NailMaterials.Files(folder,catalogue,preset)){var path=Path.Combine(folder,pair.Value!.GetValue<string>());files[pair.Key]=path;nailFiles[pair.Key]=path;}
                files=MorphBody(preset,files,Layout(state));
            }
            else if(!preparedPreview&&replay==null && overrides)throw new InvalidDataException("Aetherform body settings are not ready.");
            Guid target=source;
            if(preview && wardrobeRevision.Length==0)throw new InvalidDataException("Waiting for the background Penumbra resource index.");
            if(preview)
            {
                if(wardrobePreviews==null)throw new InvalidDataException("The preview cleanup journal is unavailable.");
                // An object return is JSON-converted by Dalamud and is not a boxed tuple.
                var created=pi.GetIpcSubscriber<string,string,(int,Guid)>("Penumbra.CreateTemporaryCollection.V6").InvokeFunc("Aetherform",context+" "+Guid.NewGuid().ToString("N"));
                target=WardrobeContract.CreatedPreview(created);
                try{wardrobePreviews.Track(target);}
                catch{Check(pi.GetIpcSubscriber<Guid,int>("Penumbra.DeleteTemporaryCollection.V5").InvokeFunc(target));throw;}
            }
            string tag=WardrobeTag+context;
            // A prepared appearance does not own any temporary body layer.
            // A switch with no gear overrides can leave the existing gear state alone.
            bool optionsOnly=preparedKey!=null&&gear.Count==0&&liveGear.GetValueOrDefault(target)==""
                &&wardrobeContexts.TryGetValue(context,out var priorLive)&&priorLive.Collection==target;
            var settingsPlan=new List<(string Directory,int Priority,Dictionary<string,List<string>> Options,bool Layer)>();
            bool publishing=false;
            try
            {
                if(preview)AssignPreviewCollection(target,actor);
                if(replay!=null)
                {
                    try{WardrobePreviewMods.Replay(pi,source,target,replay);}
                    catch{previewPlan=null;throw;}
                    AssignPreviewCollection(target,actor);
                    wardrobeContexts[context]=new(target,true,revision,Environment.TickCount64);
                    CleanupWardrobePreviews();
                    pi.GetIpcSubscriber<int,int,object>("Penumbra.RedrawObject.V5").InvokeAction(actor,0);
                    wardrobeErrors.Remove(context);
                    return "";
                }
                var previewMods=preview?WithoutNativeAppearance(source,()=>new WardrobePreviewMods(pi,source,target,root,
                    sourceSettings.Where(p=>p.Value.Enabled).SelectMany(p=>wardrobePaths.GetValueOrDefault(p.Key)??[]),
                    sourceSettings.ToDictionary(p=>p.Key,p=>p.Value.Priority),tag,PublishableFiles)):null;
                // Resolve only finished fits compatible with the requested body; no generation or permanent activation here.
                if(preview&&preparedActive.Contains(source)&&preset!=null)previewMods?.Remove(body!);
                if(preset!=null && body!=null && (preparedKey==null||gear.Count>0))
                {
                if(previewMods!=null && bodyResources!=null)
                    previewMods.Set(body,sourceSettings.TryGetValue(body,out var bodySettings)?bodySettings.Priority:profiles.RefitPriority,bodyResources);
                {
                var selectedFit=SelectedFit(preset,Layout(state),state);
                var shape=fits.WardrobeShape(root,body,source,preset.Body,preset.Customise,selectedFit);
                foreach(var (directory,meta) in wardrobeMods.Where(p=>p.Value["AetherformLayoutVersion"]?.GetValue<int>()==RefitModLayout.Version))
                {
                    if(sourceSettings.TryGetValue(directory,out var manual)&&RefitOverride.Protected(true,manual.Priority,profiles.RefitPriority))continue;
                    var matching=RefitModLayout.SizeGroup(meta)["Options"]!.AsArray().OfType<JsonObject>().FirstOrDefault(o=>o["Name"]?.GetValue<string>()==shape.Size&&o["AetherformShape"]?.GetValue<string>()==shape.Shape);
                    if(matching==null || matching["Files"] is not JsonObject redirects || redirects.Count==0 || redirects.Any(p=>!File.Exists(Path.Combine(root,directory,p.Value!.GetValue<string>()))))continue;
                    var options=sourceSettings.TryGetValue(directory,out var configured)?configured.Options.ToDictionary(p=>p.Key,p=>p.Value.ToList()):StandaloneRefit.Defaults(meta);
                    options[RefitModLayout.Sizes]=[shape.Size];
                    foreach(var settings in gear.Values)ApplyWardrobeGear(meta,directory,options,settings);
                    if(preview || gear.Count>0)
                    {
                        int gearPriority=sourceSettings.ContainsKey(directory)?configured.Priority:profiles.RefitPriority;
                        if(preview)SetWardrobeMod(target,directory,true,gearPriority,options,previewMods);
                        else settingsPlan.Add((directory,gearPriority,options,directory.EndsWith("_top",StringComparison.Ordinal)&&matching["AetherformLayerProfile"]!=null));
                    }
                }
                }
                }
                previewMods?.Publish();
                bool nativeChoices=WardrobeAppearance.HasChoices(state)||state.ContainsKey("shape:f:surface:Skin Materials");
                var native=new Dictionary<string,string>();
                if(!preparedPreview&&preparedKey==null&&appearance!=null&&(preview||nativeChoices))
                {
                    var nativePreset=NativeWardrobePreset(source,state);
                    native=NativeWardrobeFiles(source,nativePreset,previewMods?.ResolvedRedirects??files,null,BakeLook(source,nativePreset,state,preview));
                    if(preview&&LegacyTattooEnabled)
                        foreach(var pair in appearance.LegacyMaterials(native))native[pair.Key]=pair.Value;
                }
                const int priority=int.MaxValue-512;
                var overridesFiles=preview&&preset==null?new Dictionary<string,string>(nailFiles):files;
                if(preview)foreach(var pair in native)overridesFiles[pair.Key]=pair.Value;
                var published=overridesFiles.Count>0?PublishableFiles(overridesFiles):null;
                if(!preview&&!optionsOnly)
                {
                    // Do not disturb the last complete context during preparation.
                    if(wardrobeContexts.ContainsKey(context))
                    {
                        ReleaseWardrobe(context);
                        if(wardrobeContexts.ContainsKey(context))throw new InvalidOperationException("Previous wardrobe cleanup is pending.");
                    }
                    wardrobeContexts[context]=new(target,false,"",Environment.TickCount64);
                    publishing=true;
                    foreach(var row in settingsPlan)
                    {
                        SetWardrobeMod(target,row.Directory,true,row.Priority,row.Options);
                        if(row.Layer)liveLayers[row.Directory]=(row.Priority,row.Options);
                    }
                }
                if(preparedKey!=null)
                {
                    SelectPrepared(target,preparedKey);
                    liveKeys[target]=preparedKey;
                    liveGear[target]=gear.Count==0?"":gearJson;
                }
                else if(!preview&&preparedActive.Contains(target))LeavePrepared(target);
                if(published!=null)Check(pi.GetIpcSubscriber<string,Guid,Dictionary<string,string>,string,int,int>("Penumbra.AddTemporaryMod.V5").InvokeFunc(tag,target,published,preview?"":manipulations,priority));
                if(published!=null)AppearanceTrace.Published(target,preview?"preview":"wardrobe",published,priority,preview?"":manipulations);
                if(preview)
                {
                    AssignPreviewCollection(target,actor);
                    var rows=previewMods!.Published;
                    if(published!=null)rows=[..rows,new(tag,published,"",priority)];
                    previewPlan=(planKey,Environment.TickCount64+15000,rows);
                }
                else {fits.RefreshLayers();wardrobeLivePreset=preset?.Copy();wardrobeLivePresetSource=source;wardrobeNativeState=nativeChoices||preparedKey!=null?new(state):null;wardrobeNativeFiles=native;wardrobeNativeBody=new(files);wardrobeNativeGlobals=LiveRevision(source);}
                wardrobeContexts[context]=new(target,preview,revision,Environment.TickCount64);
                CleanupWardrobePreviews();
                log.Information("Configured wardrobe {Context}: actor {Actor}, source {Source}, target {Target}, enabled source mods {Mods}, snapshot redirects {Snapshot}, body redirects {Files}",context,actor,source,target,sourceSettings.Count(p=>p.Value.Enabled),previewMods?.RedirectCount??0,files.Count);
                if(preview)pi.GetIpcSubscriber<int,int,object>("Penumbra.RedrawObject.V5").InvokeAction(actor,0);
                else {nextPoll=0;if(preparedKey==null||gear.Count>0)RequestPlayerRedraw();}
                wardrobeErrors.Remove(context);
                return "";
            }
            catch
            {
                if(preview)
                {
                    if(wardrobeContexts.TryGetValue(context,out var failed)&&failed.Collection==target)wardrobeContexts.Remove(context);
                    try{DeleteWardrobeCollection(target);}catch(Exception cleanup){log.Warning(cleanup,"Failed preview collection {Collection} remains journalled for cleanup",target);}
                }
                else if(publishing)ReleaseWardrobe(context);
                throw;
            }
        }
        catch(Exception ex)
        {
            string error=ex.GetType().Name+": "+ex.Message;
            if(!wardrobeErrors.TryGetValue(context,out var previous)||previous!=error)log.Warning(ex,"Wardrobe context {Context} could not be applied",context);
            wardrobeErrors[context]=error;return ex.Message;
        }
    }
    private void ApplyWardrobeGear(JsonObject meta,string directory,Dictionary<string,List<string>> options,Dictionary<string,string> settings)
    {
        foreach(var group in meta["Groups"]!.AsArray().OfType<JsonObject>())
        {
            string name=group["Name"]!.GetValue<string>();var choices=group["Options"]!.AsArray().OfType<JsonObject>().Select(o=>o["Name"]!.GetValue<string>()).ToArray();
            if(settings.TryGetValue(ControlId(meta,directory,name),out var single))
            {if(!choices.Contains(single))throw new InvalidDataException("Saved gear option is unavailable: "+name);options[name]=[single];}
            foreach(string option in choices)
                if(settings.TryGetValue(ControlId(meta,directory,name,option),out var enabled))
                {if(!options.TryGetValue(name,out var active))options[name]=active=[];active.Remove(option);if(enabled=="true")active.Add(option);}
        }
    }
    private void AssignPreviewCollection(Guid collection,int actor)
    {
        int code=pi.GetIpcSubscriber<Guid,int,bool,int>("Penumbra.AssignTemporaryCollection.V5").InvokeFunc(collection,actor,true);
        if(code is not (0 or 1))throw new InvalidDataException($"Penumbra AssignTemporaryCollection failed for preview actor {actor} (code {code}).");
        var (valid,_,actual)=pi.GetIpcSubscriber<int,(bool,bool,(Guid,string))>("Penumbra.GetCollectionForObject.V5").InvokeFunc(actor);
        if(!valid || actual.Item1!=collection)throw new InvalidDataException($"Penumbra did not bind preview actor {actor} to its owned collection {collection}; actual {actual.Item1}.");
    }
    private void SetWardrobeMod(Guid collection,string directory,bool enabled,int priority,Dictionary<string,List<string>> options,WardrobePreviewMods? preview=null)
    {
        if(preview!=null)
        {
            if(!enabled){preview.Remove(directory);return;}
            string root=pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc();
            var manifest=wardrobeMods.GetValueOrDefault(directory)??StandaloneRefit.ReadManifest(Path.Combine(root,directory));
            preview.Set(directory,priority,ManagedBody.Resolve(manifest,options,BodyVariantCount));return;
        }
        IReadOnlyDictionary<string,IReadOnlyList<string>> values=options.ToDictionary(p=>p.Key,p=>(IReadOnlyList<string>)p.Value);
        Check(pi.GetIpcSubscriber<Guid,string,string,(bool,bool,int,IReadOnlyDictionary<string,IReadOnlyList<string>>),string,int,int>("Penumbra.SetTemporaryModSettings.V5")
            .InvokeFunc(collection,directory,"",(false,enabled,priority,values),"Aetherloom",WardrobeLock));
    }
    private ModSnapshot ReadWardrobeMod(Guid collection,string directory)
    {
        return ReadSettings(collection,directory) is {} v?new(v.Enabled,v.Priority,BodyConfiguration.Copy(v.Options),v.Inherited):new(false,0,[],true);
    }
    private void DeleteWardrobeCollection(Guid id)=>wardrobePreviews!.Delete(id,owned=>
    {
        int code=pi.GetIpcSubscriber<Guid,int>("Penumbra.DeleteTemporaryCollection.V5").InvokeFunc(owned);
        // After a Penumbra/game restart, an owned journalled ID may already be gone.
        if(!WardrobeContract.PreviewDeleted(code))Check(code);
    });
    private void ReleaseWardrobe(string context)
    {
        wardrobeErrors.Remove(context);
        if(!wardrobeContexts.TryGetValue(context,out var value))return;
        if(value.Preview)
        {
            wardrobeContexts.Remove(context);
            Recover(()=>DeleteWardrobeCollection(value.Collection));
            return;
        }
        ClearLiveState();
        wardrobeContexts[context]=value with {Revision=""};
        Recover(fits.RefreshLayers);
        bool cleaned=true;
        void Cleanup(Action work)
        {
            Recovery.Attempt(work,ex=>{cleaned=false;log.Warning(ex,"Could not release wardrobe context {Context}",context);});
        }
        Cleanup(()=>Check(pi.GetIpcSubscriber<Guid,int,int>("Penumbra.RemoveAllTemporaryModSettings.V5").InvokeFunc(value.Collection,WardrobeLock)));
        if(!liveKeys.ContainsKey(value.Collection))Cleanup(()=>Check(pi.GetIpcSubscriber<string,Guid,int,int>("Penumbra.RemoveTemporaryMod.V5").InvokeFunc(WardrobeTag+context,value.Collection,int.MaxValue-512)));
        if(cleaned)
        {
            wardrobeContexts.Remove(context);
            AppearanceTrace.Record("removed",()=>new {collection=AppearanceTrace.Digest(value.Collection.ToString()),layer="wardrobe"});
        }
        nextPoll=0;RequestPlayerRedraw();
    }
}
