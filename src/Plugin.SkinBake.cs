using Dalamud.Bindings.ImGui;

namespace Aetherform;

public sealed partial class Plugin
{
    private byte[]? skinColours;
    private bool bakedPreview;
    private (Guid Collection,string Key,long Since)? observedLook;
    private string bakeStatus="";
    private readonly Dictionary<Guid,string> wornPlans=[];

    private long nextSkinCheck;
    private string? dirtySkin,observedBakedKey;

    private string? SkinStamp()
    {
        if(!profiles.BakeLocalSkin||objects.LocalPlayer is not {} player)return null;
        return string.Join(",",new[]{1,4,7,8,10,11}.Select(i=>player.Customize[i]));
    }

    private void BakingControl()
    {
        bool enabled=profiles.BakeLocalSkin;
        ImGui.BeginDisabled(preparation!=null);
        if(ImGui.Checkbox("Bake my saved skin (experimental)",ref enabled))
        {
            profiles.BakeLocalSkin=enabled;Save();
            bakedPreview=false;previewPlan=null;failedPreparation=null;
            observedLook=null;nextPoll=0;bakeStatus=enabled?"Save to prepare baked skin.":"Shader mode selected.";
            nativeJobs.Clear();appearanceVersions.Clear();
        }
        if(enabled&&ImGui.Checkbox("Compare baked Aetherloom preview",ref bakedPreview))
            previewPlan=null;
        ImGui.EndDisabled();
        if(failedPreparation!=null&&enabled)ImGui.TextWrapped(failedPreparation+" Turn off baking to use the shader.");
        else if(bakeStatus.Length!=0)ImGui.TextWrapped(bakeStatus);
    }

    private SkinLook? BakeLook(Guid id,AetherPreset preset,Dictionary<string,string>? state=null,bool preview=false)
    {
        if(!profiles.BakeLocalSkin||preview&&!bakedPreview||!preset.Overlays.Values.Any(x=>x.Enabled))return null;
        if(appearance==null)throw new AppearancePreparingException();
        var layers=appearance.Manifest.Overlays.Where(d=>preset.Overlays.GetValueOrDefault(d.Id) is {Enabled:true} c&&d.UsesShader(c)).ToArray();
        if(layers.Length==0)return null;
        var local=pi.GetIpcSubscriber<int,(bool,bool,(Guid,string))>("Penumbra.GetCollectionForObject.V5").InvokeFunc(0);
        if(!local.Item1||local.Item3.Item1!=id)return null;
        var player=objects.LocalPlayer??throw new AppearancePreparingException();
        int Value(string name,int index)=>int.TryParse(state?.GetValueOrDefault(name),out int n)&&n>=0?n:player.Customize[index];
        var rows=layers.Select(d=>d.ResolveColor(preset.Overlays[d.Id]).W).ToArray();
        bool highlights=rows.Contains(2f);
        bool useHigh=highlights&&(Value("$highlights",7)&128)!=0;
        bool hair=rows.Contains(1f)||highlights&&!useHigh;
        if(!hair&&!highlights)return new(default,default,default);
        skinColours??=ReadGameFile("chara/xls/charamake/human.cmp")??throw new InvalidDataException("Cannot read game colours. Use shader mode.");
        var look=SkinLook.FromTable(skinColours,Value("$clan",4),Value("$gender",1),Value("$skin",8),
            Value("$hair",10),Value("$highlight",11),useHigh);
        return look with {Hair=hair?look.Hair:default,Highlights=highlights?look.Highlights:default};
    }

    // The material's actual texture names are only available after parsing it
    // on a worker. Resolve those paths on the game thread, then read off-thread.
    private byte[]? BakeInput(Guid id,string game,InputFiles inputs,CancellationToken token,Dictionary<string,string>? sources=null)
    {
        if(Path.IsPathRooted(game)||game.Contains(':')||game.Contains("..")||
            !game.EndsWith(".tex",StringComparison.OrdinalIgnoreCase))throw new InvalidDataException("Invalid skin texture: "+game);
        var path=framework.RunOnFrameworkThread(()=>
        {
            token.ThrowIfCancellationRequested();
            var (code,paths,_)=pi.GetIpcSubscriber<Guid,string[],string[],(int,string[],string[][])>("Penumbra.ResolvePaths").InvokeFunc(id,[game],[]);
            Check(code);
            return CleanInput(id,game,paths.Single());
        }).WaitAsync(token).GetAwaiter().GetResult();
        if(sources!=null)sources[game]=path;
        if(!Path.IsPathFullyQualified(path))return ReadGameFile(path);
        inputs.Observe(path);return File.ReadAllBytes(path);
    }

    private bool SkinSourcesCurrent(AppearanceBook book,Guid id,string key)
    {
        if(!book.SkinSources.TryGetValue(key,out var saved)||saved.Count==0)return true;
        var games=saved.Keys.ToArray();
        var (code,paths,_)=pi.GetIpcSubscriber<Guid,string[],string[],(int,string[],string[][])>("Penumbra.ResolvePaths").InvokeFunc(id,games,[]);
        Check(code);
        if(paths.Length!=games.Length)throw new InvalidDataException("Incomplete skin source resolution.");
        for(int i=0;i<games.Length;i++)
            if(!string.Equals(saved[games[i]],CleanInput(id,games[i],paths[i]),StringComparison.OrdinalIgnoreCase))return false;
        if(book.Dependencies.TryGetValue(key,out var stamps))
            foreach(var path in saved.Values)
                if(stamps.TryGetValue(path,out var time))nativeInputs.WatchSaved(path,time);
        return true;
    }

    private void FollowSkin(Guid id,AppearanceBook book)
    {
        if(preparation!=null||body==null||objects.LocalPlayer==null||bodyCatalog==null||Busy)return;
        string? key=wornPlans.GetValueOrDefault(id)??standaloneKeys.GetValueOrDefault(id);
        if(key==null||!book.Plans.ContainsKey(key))return;
        if(!profiles.BakeLocalSkin&&!key.StartsWith("b1-",StringComparison.Ordinal))return;
        var previous=book.Requests.GetValueOrDefault(key);
        var preset=previous!=null?WardrobePreset(id,previous):
            profiles.Presets.Assignments.GetValueOrDefault(id) is {} assigned?profiles.Presets.Items.GetValueOrDefault(assigned):null;
        if(preset==null)return;
        var layout=Layout();
        if(layout=="")return;
        var look=BakeLook(id,preset);
        if(look==null&&!key.StartsWith("b1-",StringComparison.Ordinal))return;
        var next=KeyFor(id,preset,layout,look);
        observedBakedKey=key.StartsWith("b1-",StringComparison.Ordinal)?key:null;
        if(key==next&&key.StartsWith("b1-",StringComparison.Ordinal)&&Environment.TickCount64>=nextSkinCheck)
        {
            nextSkinCheck=Environment.TickCount64+5000;
            if(!SkinSourcesCurrent(book,id,key))dirtySkin=key;
        }
        if(key==next&&dirtySkin!=key){observedLook=null;bakeStatus=profiles.BakeLocalSkin?"Saved skin ready.":"Shader mode active.";return;}
        // Customization can change several times during a Glamourer transaction.
        long now=Environment.TickCount64;
        if(observedLook is not {} pending||pending.Collection!=id||pending.Key!=next)
        {observedLook=(id,next,now);return;}
        if(now-pending.Since<500||failedPreparation!=null)return;
        if(book.Plans.ContainsKey(next)&&dirtySkin!=next&&SkinSourcesCurrent(book,id,next))
        {
            SelectPrepared(id,next);
            if(liveKeys.ContainsKey(id))liveKeys[id]=next;
            if(previous==null)standaloneKeys[id]=next;
            return;
        }
        var state=previous==null?new Dictionary<string,string>():new(previous);
        foreach(string field in new[]{"$skin","$hair","$highlights","$highlight","$gender","$clan","$race"})state.Remove(field);
        StartPreparation(id,[state],false,previous==null);
        if(preparation!=null){preparation.ReplaceWorn=key;dirtySkin=null;}
        bakeStatus="Preparing updated skin…";
    }
}
