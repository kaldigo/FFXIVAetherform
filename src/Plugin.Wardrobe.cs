using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Aetherform.Geometry;

namespace Aetherform;

public sealed partial class Plugin
{
    private sealed record WardrobeControl(string Key,string Label,string Group,string Kind,string Value,string[] Choices,bool Enabled=true,int Race=0);
    private sealed record WardrobeContext(Guid Collection,bool Preview,string Revision,long Seen);
    private readonly Dictionary<string,WardrobeContext> wardrobeContexts=[];
    private readonly Dictionary<string,string> wardrobeErrors=[];
    private WardrobePreviewLedger? wardrobePreviews;
    private const int WardrobeLock=-414276;
    private const string WardrobeTag="Aetherform wardrobe ";
    private long wardrobeCatalogueAt;
    private Dictionary<string,JsonObject> wardrobeMods=[];
    private Dictionary<string,string[]> wardrobePaths=[];
    private string wardrobeRevision="";
    private Task<(Dictionary<string,JsonObject> Mods,Dictionary<string,string[]> Paths,string Revision)>? wardrobeScan;
    private void RegisterWardrobe()
    {
        try{wardrobePreviews=new(Path.Combine(pi.GetPluginConfigDirectory(),"wardrobe-preview-collections.json"));}
        catch(Exception ex){log.Warning(ex,"Could not open the preview cleanup journal; new preview collections are disabled.");}
        pi.GetIpcProvider<string,uint,string>("Aetherform.GetWardrobeOptions.V1").RegisterFunc(WardrobeOptions);
        pi.GetIpcProvider<string,int,string,string,string>("Aetherform.ApplyWardrobeContext.V1").RegisterFunc(ApplyWardrobe);
        pi.GetIpcProvider<string,object?>("Aetherform.ReleaseWardrobeContext.V1").RegisterAction(ReleaseWardrobe);
        pi.GetIpcProvider<string>("Aetherform.GetAppearanceCapabilities.V1").RegisterFunc(AppearanceCapabilities);
        pi.GetIpcProvider<string,string>("Aetherform.GetAppearanceOverlayCatalogue.V1").RegisterFunc(WardrobeOverlayCatalogue);
        pi.GetIpcProvider<string>("Aetherform.GetAppearanceGlobals.V1").RegisterFunc(AppearanceGlobals);
        pi.GetIpcProvider<string,string,string>("Aetherform.ApplyAppearanceGlobals.V1").RegisterFunc(ApplyAppearanceGlobals);
    }
    private void DisposeWardrobe()
    {
        foreach(var context in wardrobeContexts.Keys.ToArray())ReleaseWardrobe(context);
        CleanupWardrobePreviews();
        pi.GetIpcProvider<string,uint,string>("Aetherform.GetWardrobeOptions.V1").UnregisterFunc();
        pi.GetIpcProvider<string,int,string,string,string>("Aetherform.ApplyWardrobeContext.V1").UnregisterFunc();
        pi.GetIpcProvider<string,object?>("Aetherform.ReleaseWardrobeContext.V1").UnregisterAction();
        pi.GetIpcProvider<string>("Aetherform.GetAppearanceCapabilities.V1").UnregisterFunc();
        pi.GetIpcProvider<string,string>("Aetherform.GetAppearanceOverlayCatalogue.V1").UnregisterFunc();
        pi.GetIpcProvider<string>("Aetherform.GetAppearanceGlobals.V1").UnregisterFunc();
        pi.GetIpcProvider<string,string,string>("Aetherform.ApplyAppearanceGlobals.V1").UnregisterFunc();
    }
    private void CleanupWardrobePreviews()
    {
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
        return AppearanceSource(source.Item1);
    }
    private AetherPreset WardrobePreset(Guid collection,Dictionary<string,string> state)
    {
        if(bodyCatalog==null || body==null)throw new InvalidDataException("Aetherform body settings are not ready.");
        var preset=profiles.Presets.Assignments.GetValueOrDefault(collection) is {} id && profiles.Presets.Items.TryGetValue(id,out var existing)?existing.Copy():new AetherPreset();
        // Source collection settings, including temporary selections, are authoritative.
        var current=ReadWardrobeMod(collection,body!);
        foreach(var group in bodyCatalog.Groups)
            if(current.Options.TryGetValue(group.Name,out var choices))preset.Body[group.Name]=choices.ToList();
        preset.Body=bodyCatalog.Migrate(preset.Body).Choices;BodySelection.Unify(bodyCatalog,preset.Body);
        string Pick(string key,string fallback)=>state.GetValueOrDefault(key,fallback);
        foreach(string part in new[]{"Chest","Legs","Hands","Feet"})
            if(state.TryGetValue("part:"+part,out var option))BodySelection.Set(bodyCatalog,preset.Body,part,option);
        if(state.TryGetValue("bodyhair",out var hair))
            foreach(var group in bodyCatalog.Groups.Where(g=>g.Name.Contains("Pubes",StringComparison.OrdinalIgnoreCase)))
                preset.Body[group.Name]=hair=="None"?[]:group.Options.Contains(hair)?[hair]:[];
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
        foreach(string integration in IntegrationIds.All)
            if((!state.TryGetValue("$race",out var race)||race=="4")&&state.TryGetValue("integration:"+integration,out var choice))
            {
                var setting=preset.Integration(integration);var mod=LinkedMod(integration,setting)??integrationMods.FirstOrDefault(m=>m.Family==integration);
                if(mod==null)throw new InvalidDataException("Link "+IntegrationIds.Name(integration)+" in Aetherform first.");
                setting.Managed=true;setting.Enabled=choice!="Off";setting.Choice=choice;setting.ModIdentity=mod.Identity;ValidateIntegration(integration,setting);
            }
        if(appearance==null&&WardrobeAppearance.HasChoices(state))throw new InvalidDataException("Aetherform appearance assets are still loading.");
        WardrobeAppearance.Apply(preset,state,appearance?.Manifest.Overlays??[]);
        return preset;
    }
    private void ScanWardrobeMods()
    {
        if(wardrobeScan is {IsCompleted:true} ready)
        {
            wardrobeScan=null;
            try{var next=ready.GetAwaiter().GetResult();wardrobeMods=next.Mods;wardrobePaths=next.Paths;wardrobeRevision=next.Revision;}
            catch(Exception ex){log.Debug(ex,"Could not refresh wardrobe refit metadata");}
        }
        if(wardrobeScan!=null || Environment.TickCount64<wardrobeCatalogueAt)return;
        wardrobeCatalogueAt=Environment.TickCount64+3000;
        string root=pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc();
        var installed=pi.GetIpcSubscriber<Dictionary<string,string>>("Penumbra.GetModList").InvokeFunc();
        string previousRevision=wardrobeRevision;var previous=wardrobeMods;var previousPaths=wardrobePaths;
        wardrobeScan=Task.Run(()=>
        {
            var paths=installed.Keys.Select(directory=>(Directory:directory,Folder:Path.Combine(root,directory))).Where(p=>Directory.Exists(p.Folder)).ToArray();
            string signature=string.Join('|',paths.Select(p=>p.Directory+File.GetLastWriteTimeUtc(Path.Combine(p.Folder,"meta.json")).Ticks+
                File.GetLastWriteTimeUtc(Path.Combine(p.Folder,"default_mod.json")).Ticks+
                string.Join(',',Directory.EnumerateFiles(p.Folder,"group_*.json").Order().Select(f=>f+File.GetLastWriteTimeUtc(f).Ticks))));
            string revision=Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(signature)));
            if(revision==previousRevision)return(previous,previousPaths,revision);
            var result=new Dictionary<string,JsonObject>();var pathIndex=new Dictionary<string,string[]>();
            foreach(var entry in paths)
            {
                try
                {
                    var meta=StandaloneRefit.ReadManifest(entry.Folder);
                    pathIndex[entry.Directory]=WardrobePreviewMods.CandidatePaths(meta);
                    if(!entry.Directory.StartsWith("AF ",StringComparison.Ordinal)&&!meta.ToJsonString().Contains("[AL]",StringComparison.Ordinal))continue;
                    result[entry.Directory]=meta;
                }
                catch(Exception ex)when(ex is IOException or JsonException){ }
            }
            return(result,pathIndex,revision);
        });
    }
    private bool WardrobeItem(JsonObject meta,uint item)
    {
        if(!gameData.GetExcelSheet<Lumina.Excel.Sheets.Item>().TryGetRow(item,out var row))return false;
        uint model=(uint)(row.ModelMain&0xffff);if(model==0)return false;
        string prefix=$"chara/equipment/e{model:D4}/";
        bool Contains(JsonNode? node)=>node switch{JsonObject obj=>obj.Any(p=>p.Key.StartsWith(prefix,StringComparison.OrdinalIgnoreCase)||Contains(p.Value)),JsonArray array=>array.Any(Contains),JsonValue value=>value.TryGetValue<string>(out var path)&&path.StartsWith(prefix,StringComparison.OrdinalIgnoreCase),_=>false};
        return Contains(meta);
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
                ScanWardrobeMods();foreach(var (directory,meta) in wardrobeMods.Where(p=>WardrobeItem(p.Value,item)))
                {
                    string original=meta["AetherformSource"]?.GetValue<string>()??meta["FamilySourceDirectory"]?.GetValue<string>()??directory;
                    string identity=(wardrobeMods.GetValueOrDefault(original)??meta)["Identifier"]?.ToJsonString()??original;
                    controls.AddRange(WardrobeContract.Controls(meta,identity).Select(c=>new WardrobeControl(c.Key,c.Label,"Gear configuration",c.Kind,c.Value,c.Choices)));
                }
                bool ready=false;
                if(bodyCatalog!=null&&body!=null)
                {
                    Guid source=WardrobeSource();var selected=WardrobePreset(source,state);string root=pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc();
                    var shape=fits.WardrobeShape(root,body,source,selected.Body);
                    ready=wardrobeMods.Where(p=>WardrobeItem(p.Value,item)&&p.Value["AetherformLayoutVersion"]?.GetValue<int>()==RefitModLayout.Version).Any(p=>
                        RefitModLayout.SizeGroup(p.Value)["Options"]!.AsArray().OfType<JsonObject>().Any(o=>o["Name"]?.GetValue<string>()==shape.Size&&o["AetherformShape"]?.GetValue<string>()==shape.Shape&&o["Files"] is JsonObject files&&files.Count>0&&files.All(f=>File.Exists(Path.Combine(root,p.Key,f.Value!.GetValue<string>())))));
                }
                string status=ready?"Existing refit ready.":controls.Count>0?"Refit pending - settings can be saved.":wardrobeMods.Count==0&&wardrobeScan!=null?"Discovering refit settings...":"No additional settings for this item.";
                return JsonSerializer.Serialize(new{Revision=wardrobeRevision,Status=status,RefitReady=ready,Settings=controls.DistinctBy(c=>c.Key)});
            }
            Guid collection=WardrobeSource();
            if(bodyCatalog==null||body==null)
            {
                NativeWardrobeControls(controls,NativeWardrobePreset(collection,state));
                return JsonSerializer.Serialize(new{Revision=wardrobeRevision+"|"+NativeWardrobeRevision,Status=appearance!=null?"Native appearance settings supplied by Aetherform. Body settings are not ready.":"Aetherform appearance assets are still loading.",Settings=controls});
            }
            var preset=WardrobePreset(collection,state);
            foreach(string part in new[]{"Chest","Legs"})
            {
                var choices=BodySelection.Options(bodyCatalog!,part);if(choices.Length>0)controls.Add(new("part:"+part,part=="Chest"?"Chest shape":"Leg shape","Body shape","Choice",BodySelection.Pick(preset.Body,part),choices));
            }
            foreach(var group in bodyCatalog!.Groups.Where(g=>g.Page==0&&!BodySelection.IsPart(g.Name)&&g.Name is not ("Required Files" or "Skin Materials" or "Fur Materials")&&!g.Name.Contains("nail Options",StringComparison.Ordinal)))
            {
                if(group.Multiple)foreach(var option in group.Options)controls.Add(new("flag:"+group.Name+":"+option,option,"Body shape","Toggle",preset.Body[group.Name].Contains(option)?"true":"false",[]));
                else controls.Add(new("body:"+group.Name,group.Name,"Body shape","Choice",preset.Body[group.Name].FirstOrDefault()??group.Defaults.FirstOrDefault()??"",group.Options));
            }
            foreach(var group in bodyCatalog!.Groups.Where(g=>(g.Page==1||g.Name is "Skin Materials" or "Fur Materials")&&!g.Name.Contains("Pubes",StringComparison.OrdinalIgnoreCase)&&!g.Name.Contains("nail",StringComparison.OrdinalIgnoreCase)))
            {
                if(group.Multiple)foreach(var option in group.Options)controls.Add(new("flag:"+group.Name+":"+option,option,"Body detail","Toggle",preset.Body[group.Name].Contains(option)?"true":"false",[]));
                else controls.Add(new("body:"+group.Name,group.Name,"Body detail","Choice",preset.Body[group.Name].FirstOrDefault()??group.Defaults.FirstOrDefault()??"",group.Options));
            }
            var hair=bodyCatalog.Groups.Where(g=>g.Name.Contains("Pubes",StringComparison.OrdinalIgnoreCase)).ToArray();
            if(hair.Length>0)controls.Add(new("bodyhair","Body hair","Body detail","Choice",hair.SelectMany(g=>preset.Body[g.Name]).FirstOrDefault()??"None",hair.SelectMany(g=>g.Options).Prepend("None").Distinct().ToArray()));
            var nails=BodySelection.Options(bodyCatalog,"Hands");if(nails.Length>0)controls.Add(new("part:Hands","Nail shape","Nails","Choice",BodySelection.Pick(preset.Body,"Hands"),nails));
            foreach(bool fingers in new[]{true,false})
            {
                string key=fingers?"fingers":"toes",prefix=fingers?"Fingernail Options":"Toenail Options",label=fingers?"fingernails":"toenails";
                var groups=bodyCatalog.Groups.Where(g=>g.Name.StartsWith(prefix,StringComparison.Ordinal)).ToArray();
                if(groups.Length>0)controls.Add(new("paint:"+key,"Paint "+label,"Nails","Toggle",groups.All(g=>preset.Body[g.Name].Contains("Painted Nails"))?"true":"false",[]));
            }
            foreach(var (key,label,value) in new[]{("Finger1","Fingernails · Colour 1",preset.Nails.Finger1),("Finger2","Fingernails · Colour 2",preset.Nails.Finger2),("Toe1","Toenails · Colour 1",preset.Nails.Toe1),("Toe2","Toenails · Colour 2",preset.Nails.Toe2)})controls.Add(new("nail:"+key,label,"Nails","Color",value,[]));
            foreach(string id in IntegrationIds.All)
            {
                // Keep explicit legacy saved choices editable without presenting
                // standalone mods as the only path on native-capable versions.
                if(appearance!=null&&!state.ContainsKey("integration:"+id))continue;
                var choice=preset.Integration(id);var mod=LinkedMod(id,choice)??integrationMods.FirstOrDefault(m=>m.Family==id);
                controls.Add(new("integration:"+id,id==IntegrationIds.Stripe?"Aetherstripe":"Aethertuft tips","Miqo'te","Choice",choice.Enabled?choice.Choice:"Off",(mod?.Groups.GetValueOrDefault(IntegrationGroup(id))??[]).Prepend("Off").ToArray(),mod!=null,4));
            }
            NativeWardrobeControls(controls,preset);
            return JsonSerializer.Serialize(new{Revision=wardrobeRevision+"|"+NativeWardrobeRevision,Status="Settings supplied by Aetherform",Settings=controls});
        }
        catch(Exception ex){return JsonSerializer.Serialize(new{Status=ex.Message,Settings=Array.Empty<WardrobeControl>()});}
    }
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
            if(state.Count==0 && gear.Count==0 && context.EndsWith("Live",StringComparison.Ordinal)){ReleaseWardrobe(context);return "";}
            Guid source=WardrobeSource();ScanWardrobeMods();
            var (code,sourceSettings)=WardrobeContract.EffectiveSettings(source,pi.GetIpcSubscriber<Guid,bool,bool,int,(int,Dictionary<string,(bool Enabled,int Priority,Dictionary<string,List<string>> Options,bool Inherited,bool Temporary)>?)>("Penumbra.GetAllModSettings").InvokeFunc);
            Check(code);if(sourceSettings==null)throw new InvalidDataException("Penumbra settings are unavailable.");
            string snapshot=JsonSerializer.Serialize(sourceSettings.Where(p=>p.Value.Enabled).OrderBy(p=>p.Key).Select(p=>new{Mod=p.Key,p.Value.Priority,p.Value.Options}));
            string revision=source+"|"+json+"|"+gearJson+"|"+bodyDataRevision+"|"+wardrobeRevision+"|"+NativeWardrobeRevision+"|"+Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(snapshot)));
            if(wardrobeContexts.TryGetValue(context,out var existing)&&existing.Revision==revision)
            {
                if(existing.Preview)AssignPreviewCollection(existing.Collection,actor);
                wardrobeContexts[context]=existing with{Seen=Environment.TickCount64};
                wardrobeErrors.Remove(context);
                return "";
            }
            if(wardrobeContexts.TryGetValue(context,out var oldLive)&&!oldLive.Preview&&oldLive.Collection!=source)ReleaseWardrobe(context);
            string root=pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc();
            bool overrides=WardrobeAppearance.RequiresBody(state)||gear.Count>0;
            AetherPreset? preset=null;ManagedBody.Resolved? bodyResources=null;var nailFiles=new Dictionary<string,string>();var files=new Dictionary<string,string>();string manipulations="";
            if(bodyCatalog!=null && body!=null && (overrides || sourceSettings.TryGetValue(body,out var enabledBody)&&enabledBody.Enabled))
            {
                preset=WardrobePreset(source,state);string folder=Path.Combine(root,body);
                var catalogue=ManagedBody.ReadCatalogue(folder);var resolved=ManagedBody.Resolve(catalogue,preset.Body,BodyVariantCount);bodyResources=resolved;files=resolved.Paths(folder);manipulations=resolved.Manipulations();
                foreach(var pair in NailMaterials.Files(folder,catalogue,preset)){var path=Path.Combine(folder,pair.Value!.GetValue<string>());files[pair.Key]=path;nailFiles[pair.Key]=path;}
            }
            else if(overrides)throw new InvalidDataException("Aetherform body settings are not ready.");
            bool preview=context.EndsWith("Preview",StringComparison.Ordinal);Guid target=source;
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
            try
            {
                if(preview)AssignPreviewCollection(target,actor);
                var previewMods=preview?WithoutNativeAppearance(source,()=>new WardrobePreviewMods(pi,source,target,root,
                    sourceSettings.Where(p=>p.Value.Enabled).SelectMany(p=>wardrobePaths.GetValueOrDefault(p.Key)??[]),
                    sourceSettings.ToDictionary(p=>p.Key,p=>p.Value.Priority),tag)):null;
                // Resolve only finished fits compatible with the requested body; no generation or permanent activation here.
                if(preset!=null && body!=null)
                {
                if(previewMods!=null && bodyResources!=null)
                    previewMods.Set(body,sourceSettings.TryGetValue(body,out var bodySettings)?bodySettings.Priority:profiles.RefitPriority,bodyResources);
                var shape=fits.WardrobeShape(root,body,source,preset.Body);
                foreach(var (directory,meta) in wardrobeMods.Where(p=>p.Value["AetherformLayoutVersion"]?.GetValue<int>()==RefitModLayout.Version))
                {
                    if(sourceSettings.TryGetValue(directory,out var manual)&&RefitOverride.Protected(true,manual.Priority,profiles.RefitPriority))continue;
                    var matching=RefitModLayout.SizeGroup(meta)["Options"]!.AsArray().OfType<JsonObject>().FirstOrDefault(o=>o["Name"]?.GetValue<string>()==shape.Size&&o["AetherformShape"]?.GetValue<string>()==shape.Shape);
                    if(matching==null || matching["Files"] is not JsonObject redirects || redirects.Count==0 || redirects.Any(p=>!File.Exists(Path.Combine(root,directory,p.Value!.GetValue<string>()))))continue;
                    var options=sourceSettings.TryGetValue(directory,out var configured)?configured.Options.ToDictionary(p=>p.Key,p=>p.Value.ToList()):StandaloneRefit.Defaults(meta);
                    options[RefitModLayout.Sizes]=[shape.Size];
                    foreach(var settings in gear.Values)ApplyWardrobeGear(meta,directory,options,settings);
                    if(preview || gear.Count>0)SetWardrobeMod(target,directory,true,sourceSettings.ContainsKey(directory)?configured.Priority:profiles.RefitPriority,options,previewMods);
                }
                foreach(string id in IntegrationIds.All)
                {
                    if(state.TryGetValue("$race",out var race)&&race!="4")continue;
                    var choice=preset.Integration(id);if(!choice.Managed)continue;var mod=LinkedMod(id,choice)!;
                    var settings=ReadWardrobeMod(source,mod.Directory);var options=settings.Options.ToDictionary(p=>p.Key,p=>p.Value.ToList());
                    if(choice.Enabled){options[IntegrationGroup(id)]=[choice.Choice];if(id==IntegrationIds.Tuft)options["Earring fit"]=["Aetherform / YAS / IVCS skeleton"];}
                    SetWardrobeMod(target,mod.Directory,choice.Enabled,settings.Priority,options,previewMods);
                    if(previewMods!=null)log.Information("Preview integration {Integration}: enabled {Enabled}, choice {Choice}, priority {Priority}, winning redirects {Count}.",
                        id,choice.Enabled,choice.Choice,settings.Priority,previewMods.WinningRedirects(mod.Directory));
                }
                }
                previewMods?.Publish();
                var native=appearance!=null&&(preview||WardrobeAppearance.HasChoices(state))
                    ?NativeWardrobeFiles(source,NativeWardrobePreset(source,state),previewMods?.ResolvedRedirects??files):new Dictionary<string,string>();
                const int priority=int.MaxValue-512;
                var overridesFiles=preview?new Dictionary<string,string>(nailFiles):files;
                if(preview)foreach(var pair in native)overridesFiles[pair.Key]=pair.Value;
                if(overridesFiles.Count>0)Check(pi.GetIpcSubscriber<string,Guid,Dictionary<string,string>,string,int,int>("Penumbra.AddTemporaryMod.V5").InvokeFunc(tag,target,overridesFiles,preview?"":manipulations,priority));
                if(preview)AssignPreviewCollection(target,actor);
                else {wardrobeNativeState=WardrobeAppearance.HasChoices(state)?new(state):null;wardrobeNativeFiles=native;wardrobeNativeBody=new(files);wardrobeNativeGlobals=source+"|"+NativeWardrobeRevision;}
                wardrobeContexts[context]=new(target,preview,revision,Environment.TickCount64);
                CleanupWardrobePreviews();
                log.Information("Configured wardrobe {Context}: actor {Actor}, source {Source}, target {Target}, enabled source mods {Mods}, snapshot redirects {Snapshot}, body redirects {Files}",context,actor,source,target,sourceSettings.Count(p=>p.Value.Enabled),previewMods?.RedirectCount??0,files.Count);
                pi.GetIpcSubscriber<int,int,object>("Penumbra.RedrawObject.V5").InvokeAction(preview?actor:0,0);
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
                else ReleaseWardrobe(context);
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
        var result=WardrobeContract.EffectiveSettings(collection,(Guid source,bool ignoreInheritance,bool ignoreTemporary,int key)=>
            pi.GetIpcSubscriber<Guid,string,string,bool,bool,int,(int,(bool,int,Dictionary<string,List<string>>,bool,bool)?)>("Penumbra.GetCurrentModSettingsWithTemp")
                .InvokeFunc(source,directory,"",ignoreInheritance,ignoreTemporary,key));
        Check(result.Item1);
        return result.Item2 is {} value?new(value.Item1,value.Item2,BodyConfiguration.Copy(value.Item3),value.Item4):new(false,0,[],true);
    }
    private void DeleteWardrobeCollection(Guid id)=>wardrobePreviews!.Delete(id,owned=>
    {
        int code=pi.GetIpcSubscriber<Guid,int>("Penumbra.DeleteTemporaryCollection.V5").InvokeFunc(owned);
        // After a Penumbra/game restart, an owned journalled ID may already be gone.
        if(!WardrobeContract.PreviewDeleted(code))Check(code);
    });
    private void ReleaseWardrobe(string context)
    {
        if(context=="Aetherloom.Live"){wardrobeNativeState=null;wardrobeNativeFiles.Clear();wardrobeNativeBody.Clear();wardrobeNativeGlobals="";}
        wardrobeErrors.Remove(context);
        if(!wardrobeContexts.Remove(context,out var value))return;
        try
        {
            if(value.Preview)DeleteWardrobeCollection(value.Collection);
            else
            {
                Check(pi.GetIpcSubscriber<Guid,int,int>("Penumbra.RemoveAllTemporaryModSettings.V5").InvokeFunc(value.Collection,WardrobeLock));
                Check(pi.GetIpcSubscriber<string,Guid,int,int>("Penumbra.RemoveTemporaryMod.V5").InvokeFunc(WardrobeTag+context,value.Collection,int.MaxValue-512));
                pi.GetIpcSubscriber<int,int,object>("Penumbra.RedrawObject.V5").InvokeAction(0,0);
            }
        }
        catch(Exception ex){log.Warning(ex,"Could not release wardrobe context {Context}",context);}
    }
}
