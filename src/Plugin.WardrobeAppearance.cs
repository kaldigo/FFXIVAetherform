using System.Text.Json;

namespace Aetherform;

public sealed partial class Plugin
{
    private string wardrobeSession=Guid.NewGuid().ToString("N");
    private Dictionary<string,string>? wardrobeNativeState;
    private Dictionary<string,string> wardrobeNativeFiles=[];
    private Dictionary<string,string> wardrobeNativeBody=[];
    private string wardrobeNativeGlobals="";
    private InputFiles nativeInputs=new();
    private long inputRevision,nextInputCheck;
    private Task<bool>? inputCheck;
    private string LiveRevision(Guid source)
    {
        var book=profiles.Presets;
        var options=book.Miqote;
        var preset=book.Assignments.GetValueOrDefault(source) is {} id?book.Items.GetValueOrDefault(id):null;
        bool ears=options.ReplacementEars&&AppearanceTarget.Includes(options.EarCollections,source);
        return JsonSerializer.Serialize(new {source,skin=SkinStamp(),inputRevision,profiles.BakeLocalSkin,bakedPreview,wardrobeRevision,body,bodyDataRevision,
            ready=appearance!=null,customiseCatalogueRevision,preset,
            tails=AppearanceTarget.Includes(options.TailCollections,source),ears,tips=ears&&(preset?.HighlightTips??options.HighlightTips)});
    }
    private void CheckNativeInputs()
    {
        if(inputCheck is {IsCompleted:true} check)
        {
            inputCheck=null;
            if(check.GetAwaiter().GetResult()){nextSkinCheck=0;dirtySkin=observedBakedKey;inputRevision++;nativeJobs.Clear();nativeInputs=new();previewPlan=null;}
        }
        if(inputCheck!=null||nativeInputs.Empty||Environment.TickCount64<nextInputCheck)return;
        nextInputCheck=Environment.TickCount64+5000;
        var inputs=nativeInputs;
        var token=downloadLifetime.Token;
        inputCheck=background.Track(Task.Run(()=>inputs.Changed(token),token));
    }
    private string NativeWardrobeRevision=>JsonSerializer.Serialize(new{Ready=appearance!=null,profiles.BakeLocalSkin,bakedPreview,Global=profiles.Presets.Miqote,profiles.Presets.Assignments,CustomiseCatalogue=customiseCatalogueRevision,Presets=profiles.Presets.Items.Select(p=>new{p.Key,p.Value.Body,p.Value.Shapes,p.Value.Physics,p.Value.Nails,p.Value.Overlays,p.Value.OverlayOrder,p.Value.HighlightTips,GeometryMorph=p.Value.Customise?.Revision})});
    private string AppearanceCapabilities()=>JsonSerializer.Serialize(new{Version=1,Session=wardrobeSession,Revision=NativeWardrobeRevision,Ready=appearance!=null,SkinBaking=profiles.BakeLocalSkin,Overlays=true,OverlayLists=true,PerPresetEarTips=true,GlobalScopes=true,CollectionTargets=true,VanillaEarTufts=false,VanillaHighlightTips=false,ReplacementEarringFitting=false,TattooArtwork=appearance?.Manifest.Overlays.Any(d=>d.Id!="clan-marks")==true,MultiColorOverlays=true});
    private string WardrobeOverlayCatalogue(string json)
    {
        var definitions=appearance?.Manifest.Overlays.Select(d=>new{d.Id,d.Name,Colors=d.ColorChoices,Channels=d.ColorChannels,Defaults=d.CustomDefaults,SupportsCustom=d.Method==OverlayMethod.Shader,d.Author,d.Website}).ToArray();
        object[] rows=[];string status=appearanceStatus;
        try
        {
            if(appearance!=null)
            {
                var state=JsonSerializer.Deserialize<Dictionary<string,string>>(json)??[];
                var preset=NativeWardrobePreset(WardrobeSource(),state);
                // The wardrobe contract includes disabled selected layers. The
                // native editor's Rows helper intentionally shows active layers only.
                rows=preset.OverlayOrder.Concat(preset.Overlays.Where(p=>p.Value.Enabled).Select(p=>p.Key)).Distinct().Select(id=>
                {
                    var definition=appearance.Manifest.Overlays.FirstOrDefault(d=>d.Id==id);
                    var choice=preset.Overlays.GetValueOrDefault(id)??definition?.NewChoice()??new();
                    return (object)new{Id=id,choice.Enabled,choice.Color,CustomColors=Enumerable.Range(0,definition?.ColorChannels.Length??1).Select(i=>definition?.CustomColor(choice,i)??choice.Custom).ToArray()};
                }).ToArray();
            }
        }
        catch(Exception ex){status=ex.Message;}
        return JsonSerializer.Serialize(new{Version=1,Ready=appearance!=null,Revision=NativeWardrobeRevision,Status=status,Definitions=definitions,Rows=rows});
    }
    private string AppearanceGlobals()=>JsonSerializer.Serialize(new{Revision=JsonSerializer.Serialize(profiles.Presets.Miqote),CollectionTargets=true,Tails=JsonSerializer.Serialize(profiles.Presets.Miqote.TailCollections??[]),Ears=JsonSerializer.Serialize(profiles.Presets.Miqote.EarCollections??[]),Collections=collections.OrderBy(p=>p.Value,StringComparer.OrdinalIgnoreCase).ThenBy(p=>p.Key).Where(p=>p.Key!=Guid.Empty).Select(p=>new{Id=p.Key.ToString(),Name=p.Value}),ReplacementEars=profiles.Presets.Miqote.ReplacementEars,Status=appearanceStatus});
    private string ApplyAppearanceGlobals(string expected,string json)
    {
        try
        {
            if(appearance==null)throw new InvalidDataException("Aetherform appearance assets are not ready.");
            if(Changes>0)throw new InvalidDataException("Apply or discard pending changes in Aetherform first.");
            var values=JsonSerializer.Deserialize<Dictionary<string,string>>(json)??throw new InvalidDataException("Missing appearance settings.");
            var next=WardrobeAppearance.GlobalUpdate(profiles.Presets.Miqote,expected,values,collections.Keys);
            var before=profiles.Presets.Miqote;
            try{profiles.Presets.Miqote=next;Save();}catch{profiles.Presets.Miqote=before;throw;}
            if(editBook!=null)DiscardPreset();
            foreach(var id in preparedActive.ToArray())
                if(liveKeys.ContainsKey(id)&&wardrobeNativeState!=null&&wardrobeLivePresetSource==id)
                    pendingLive[id]=new(wardrobeNativeState);
                else if(standaloneKeys.ContainsKey(id))RefreshStandalone(id);
            return "";
        }
        catch(Exception ex){return ex.Message;}
    }
    private void NativeWardrobeControls(List<WardrobeControl> controls,AetherPreset preset,Guid source)
    {
        if(appearance==null)return;
        foreach(var definition in appearance.Manifest.Overlays)
        {
            var choice=preset.Overlays.GetValueOrDefault(definition.Id)??definition.NewChoice();
            string prefix=WardrobeAppearance.Prefix+"overlay:"+definition.Id+":";
            controls.Add(new(prefix+"enabled",definition.Name,"Marks & tattoos","Toggle",choice.Enabled?"true":"false",[]));
            controls.Add(new(prefix+"color",definition.Name+" colour","Marks & tattoos","Choice",choice.Color,definition.ColorChoices,choice.Enabled));
            if(choice.Color=="Custom"&&definition.Method==OverlayMethod.Shader)
                for(int i=0;i<definition.ColorChannels.Length;i++)
                    controls.Add(new(prefix+(i==0?"custom":"custom:"+i),definition.Name+" "+definition.ColorChannels[i],"Marks & tattoos","Color",definition.CustomColor(choice,i),[],choice.Enabled));
        }
        var options=profiles.Presets.Miqote;
        controls.Add(new(WardrobeAppearance.Tips,"Ear tips","Miqo'te","Choice",(preset.HighlightTips??options.HighlightTips)?"Highlights":"Off",["Off","Highlights"],AppearanceTarget.Includes(options.EarCollections,source)&&options.ReplacementEars,4));
    }
    private AetherPreset NativeWardrobePreset(Guid source,IReadOnlyDictionary<string,string> state)
    {
        if(appearance==null&&WardrobeAppearance.HasChoices(state))throw new InvalidDataException("Aetherform appearance assets are still loading.");
        var preset=profiles.Presets.Assignments.GetValueOrDefault(source) is {} id&&profiles.Presets.Items.TryGetValue(id,out var existing)?existing.Copy():new AetherPreset{Id=Guid.Empty};
        WardrobeAppearance.Apply(preset,state,appearance?.Manifest.Overlays??[]);
        if(state.TryGetValue("shape:f:surface:Skin Materials",out var finish))preset.Shapes["shape:f:surface:Skin Materials"]=finish;
        ApplyWardrobeMorph(preset,state);
        appearance?.Validate(preset.Overlays);
        return preset;
    }
    private T WithoutNativeAppearance<T>(Guid source,Func<T> read)
    {
        bool published=appearanceCollections.Contains(source);
        try{if(published)RemoveAppearance(source);return read();}
        finally
        {
            if(published&&!appearanceCollections.Contains(source)&&appearancePublished.TryGetValue(source,out var files))
            {
                PublishAppearance(source,files);
            }
        }
    }
    // Resolve clean inputs with only our native overlays suspended. No collection
    // settings are edited and no redraw occurs while these inputs are captured.
    private sealed class AppearancePreparingException():Exception("Preparing appearance resources…");
    private sealed class NativeFiles:Dictionary<string,string>
    {
        internal readonly Dictionary<string,string> Textures=[];
    }
    private readonly Dictionary<string,Task<Dictionary<string,string>>> nativeJobs=[];
    private Dictionary<string,string> NativeWardrobeFiles(Guid source,AetherPreset preset,IReadOnlyDictionary<string,string>? bodyFiles=null,Dictionary<string,string>? cleanInputs=null,SkinLook? bake=null)
    {
        var assets=appearance??throw new InvalidDataException("Aetherform appearance assets are still loading.");
        var options=profiles.Presets.Miqote;
        var result=new NativeFiles();
        Dictionary<string,string> BuildNative()
        {
            string[] candidates=assets.Manifest.OverlayMaterials.Concat(UsesPores(preset)?FaceMaterials():faceMaterials??[]).Concat(assets.Manifest.Overlays.SelectMany(d=>d.TextureOptions.Values.SelectMany(o=>o.Keys)))
                .Concat(assets.Manifest.HighlightTips.Keys).Concat(AppearanceTarget.Includes(options.EarCollections,source)&&options.ReplacementEars?assets.Manifest.Models.Keys:[])
                .Append("shader/sm5/shpk/skin.shpk").Distinct().ToArray();
            var (resolveCode,resolved,_)=pi.GetIpcSubscriber<Guid,string[],string[],(int,string[],string[][])>("Penumbra.ResolvePaths").InvokeFunc(source,candidates,[]);
            Check(resolveCode);if(resolved.Length!=candidates.Length)throw new InvalidDataException("Incomplete appearance source resolution.");
            var resolvedPaths=candidates.Zip(resolved).ToDictionary(p=>p.First,p=>p.Second);
            Book(source);
            foreach(var game in candidates)
            {
                var input=CleanInput(source,game,resolvedPaths[game]);
                resolvedPaths[game]=input;
                if(cleanInputs!=null)cleanInputs[game]=input;
            }
            // Only resolve Penumbra paths on the framework thread.
            var bodySnapshot=bodyFiles==null?new Dictionary<string,string>():new Dictionary<string,string>(bodyFiles);
            var previous=cleanInputs!=null?new HashSet<string>():appearancePublished.GetValueOrDefault(source)?.Keys.ToHashSet()??[];
            string modRoot=ModRoot();
            string jobKey=AppearanceAssets.Hash(System.Text.Encoding.UTF8.GetBytes(JsonSerializer.Serialize(new{
                source,bakeKey=bake==null?"":JsonSerializer.Serialize(bake,new JsonSerializerOptions{IncludeFields=true}),preparing=cleanInputs!=null,Preset=preset.Revision,options,Paths=resolvedPaths,Body=bodySnapshot,wardrobeRevision,previous=previous.Order(),modRoot,body,inputRevision})));
            if(nativeJobs.TryGetValue(jobKey,out var ready))
            {
                if(!ready.IsCompleted)throw new AppearancePreparingException();
                if(ready.IsCompletedSuccessfully)
                {
                    var copy=new NativeFiles();
                    foreach(var row in ready.Result)copy[row.Key]=row.Value;
                    if(ready.Result is NativeFiles files)
                        foreach(var row in files.Textures)copy.Textures[row.Key]=row.Value;
                    return copy;
                }
                nativeJobs.Remove(jobKey);
                ready.GetAwaiter().GetResult();
            }
            var faces=UsesPores(preset)?FaceMaterials():faceMaterials??[];
            string configRoot=pi.GetPluginConfigDirectory();
            string? bodyDirectory=body;
            preset=preset.Copy();
            options=options.Copy();
            var token=downloadLifetime.Token;
            if(nativeJobs.Count>8)
                foreach(var key in nativeJobs.Where(p=>p.Value.IsCompleted).Select(p=>p.Key).ToArray())nativeJobs.Remove(key);
            var inputs=nativeInputs;
            nativeJobs[jobKey]=background.Track(Task.Run(()=>
            {
            var captured=new Dictionary<string,byte[]?>();
            byte[]? Read(string game)
            {
                token.ThrowIfCancellationRequested();
                if(captured.TryGetValue(game,out var cached))return cached;
                if(game=="shader/sm5/shpk/skin.shpk")return captured[game]=ReadGameFile(game);
                if(!bodySnapshot.ContainsKey(game)&&!resolvedPaths.ContainsKey(game)&&bake!=null)
                    return BakeInput(source,game,inputs,token,result.Textures);
                string path=bodySnapshot.TryGetValue(game,out var bodyPath)?bodyPath:resolvedPaths[game];
                if(bake!=null&&!bodySnapshot.ContainsKey(game)&&game.EndsWith(".mtrl",StringComparison.OrdinalIgnoreCase))
                    result.Textures[game]=path;
                if(Path.IsPathFullyQualified(path))inputs.Observe(path);
                return captured[game]=Path.IsPathFullyQualified(path)?File.ReadAllBytes(path):ReadGameFile(path);
            }
            // Mask any previously applied native overlay, including traditional
            // redirects, when the next preset disables it.
            foreach(string game in assets.Manifest.OverlayMaterials.Concat(faces).Concat(assets.Manifest.Overlays.SelectMany(d=>d.TextureOptions.Values.SelectMany(o=>o.Keys))).Distinct()
                .Where(game=>previous.Contains(game)))
                if(Read(game) is {} bytes)result[game]=assets.Store(bytes,Path.GetExtension(game));
            if(UsesPores(preset))
            {
                foreach(var game in faces)Read(game);
            }
            foreach(var pair in assets.Overlays(preset.Overlays,Read,OverlayList.Rows(preset),bake,token))result[pair.Key]=pair.Value;
            if(UsesPores(preset))ApplyPores(assets,result,captured);
            if(AppearanceTarget.Includes(options.TailCollections,source))foreach(var pair in assets.Files(assets.Manifest.Tails))result[pair.Key]=pair.Value;
            if(AppearanceTarget.Includes(options.EarCollections,source)&&options.ReplacementEars)
            {
                foreach(var pair in assets.Files(assets.Manifest.ReplacementEars))result[pair.Key]=pair.Value;
                // Off must mask an inherited Highlights selection too.
                foreach(string game in assets.Manifest.HighlightTips.Keys)
                    if(!result.ContainsKey(game)&&Read(game) is {} bytes)result[game]=assets.Store(bytes,Path.GetExtension(game));
                if(preset.HighlightTips??options.HighlightTips)foreach(var pair in assets.Files(assets.Manifest.HighlightTips))result[pair.Key]=pair.Value;
                foreach(var (game,recipe) in assets.Manifest.Models)
                    if(Read(game) is {} original&&AppearanceAssets.Hash(original)==recipe.SourceHash)result[game]=assets.Generate(recipe,original);
            }
            token.ThrowIfCancellationRequested();
            return cleanInputs!=null?result:new SyncedResources().Prepare(modRoot,bodyDirectory,configRoot,result);
            },token));
            throw new AppearancePreparingException();
        }
        return cleanInputs!=null||preparedActive.Contains(source)?BuildNative():WithoutNativeAppearance(source,BuildNative);
    }
}
