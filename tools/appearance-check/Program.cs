using System.Numerics;
using System.Text;
using System.Text.Json;
using Aetherform;

void Check(bool value,string message) { if (!value) throw new Exception(message); }
void Reject(Action action,string message) { try { action(); } catch (InvalidDataException) { return; } throw new Exception(message); }
if(args is ["--bake-samples"]){BakeChecks.Samples();return;}
BakeChecks.Run();
if(args.Length==5&&args[0]=="--bake")
{
    var scratch=Directory.CreateTempSubdirectory("af-bake-");
    try{BakeChecks.Assets(new AppearanceAssets(args[1],scratch.FullName),args[2],args[3],args[4]);}
    finally{scratch.Delete(true);}
    return;
}
if(args.Length==3 && args[0]=="--faces")
{
    string testRoot=Path.Combine(Path.GetTempPath(),"af-face-check-"+Guid.NewGuid().ToString("N"));
    try
    {
        var assets=new AppearanceAssets(args[1],testRoot);
        var faces=assets.Manifest.CleanMaterialHashes.Keys.ToDictionary(k=>k,k=>File.ReadAllBytes(Path.Combine(args[2],k)));
        var faceShader=File.ReadAllBytes(Path.Combine(args[2],"shader/sm5/shpk/skin.shpk"));
        foreach(string color in new[]{"Highlights","Hair"})
        {
            var paths=assets.Overlays(new(){{"clan-marks",new(){Enabled=true,Color=color}}},
                game=>game=="shader/sm5/shpk/skin.shpk"?faceShader:faces.GetValueOrDefault(game));
            foreach(var (face,original) in faces)
            {
                var marked=File.ReadAllBytes(paths[face]);
                var pores=AppearanceMaterial.Pores(marked);
                string clean=AppearanceMaterial.DiffusePath(marked);
                Check(paths.ContainsKey(clean)&&paths[clean]==assets.Asset(assets.Manifest.CleanDiffuse[face]),"Missing clean face "+face);
                Check(pores!=null && AppearanceMaterial.DiffusePath(pores)==clean && pores[12]==marked[12]
                    && pores[12]>original[12] && pores.Zip(marked).Count(p=>p.First!=p.Second)<=4,"Finish lost overlay "+face);
            }
            Console.WriteLine($"{faces.Count} clean clan faces retain {color} overlay and Pores.");
        }
    }
    finally{if(Directory.Exists(testRoot))Directory.Delete(testRoot,true);}
    return;
}
if(args.Length==3&&args[0]=="--models")
{
    string modelRoot=Path.Combine(Path.GetTempPath(),"af-ear-model-check-"+Guid.NewGuid().ToString("N"));
    try
    {
        var assets=new AppearanceAssets(args[1],modelRoot);
        int checkedModels=0;
        foreach(var (game,recipe) in assets.Manifest.Models)
        {
            byte[] nativeModel=File.ReadAllBytes(Path.Combine(args[2],game));
            byte[] original=AppearanceAssets.ApplyRecipe(nativeModel,File.ReadAllBytes(assets.Asset(recipe.Patch)));
            byte[] actual=File.ReadAllBytes(assets.Generate(recipe,nativeModel));
            byte[] earless=AppearanceAssets.HideEarTriangles((byte[])original.Clone(),recipe.HiddenEarRanges);
            Check(AppearanceAssets.Hash(earless)==recipe.EarlessHash,"Corrected ear model hash differs: "+game);
            byte[] expected=recipe.ScalpPatch.Length>0?AppearanceAssets.ApplyRecipe(earless,File.ReadAllBytes(assets.Asset(recipe.ScalpPatch))):earless;
            Check(actual.SequenceEqual(expected)&&AppearanceAssets.Hash(actual)==(recipe.ScalpHash.Length>0?recipe.ScalpHash:recipe.EarlessHash),"Final scalp/ear model differs: "+game);
            int cursor=0;
            foreach(var range in recipe.HiddenEarRanges)
            {
                Check(original.AsSpan(cursor,range[0]-cursor).SequenceEqual(earless.AsSpan(cursor,range[0]-cursor)),"Unrelated model data changed: "+game);
                Check(earless.AsSpan(range[0],range[1]).IndexOfAnyExcept((byte)0)<0,"Native ear indices remain drawable: "+game);
                cursor=range[0]+range[1];
            }
            Check(original.AsSpan(cursor).SequenceEqual(earless.AsSpan(cursor)),"Replacement ears or trailing data changed: "+game);
            checkedModels++;
        }
        Console.WriteLine($"Verified actual generation of {checkedModels} hair/face models: native ear removal, preserved source data and final scalp-coverage hashes.");
    }
    finally { if(Directory.Exists(modelRoot))Directory.Delete(modelRoot,true); }
    return;
}
byte[] earTriangles=Enumerable.Range(1,30).Select(i=>(byte)i).ToArray();
byte[] hiddenTriangles=AppearanceAssets.HideEarTriangles((byte[])earTriangles.Clone(),[[6,6],[18,6]]);
Check(hiddenTriangles.AsSpan(6,6).IndexOfAnyExcept((byte)0)<0&&hiddenTriangles.AsSpan(18,6).IndexOfAnyExcept((byte)0)<0,"Full-mesh native ear triangles remain drawable");
Check(hiddenTriangles.Take(6).SequenceEqual(earTriangles.Take(6))&&hiddenTriangles.Skip(12).Take(6).SequenceEqual(earTriangles.Skip(12).Take(6))&&hiddenTriangles.Skip(24).SequenceEqual(earTriangles.Skip(24)),"Ear removal damaged hair or replacement-ear indices");
foreach(var ranges in new int[][][]{[[1,6]],[[0,7]],[[24,12]],[[12,6],[6,6]]})
    Reject(()=>AppearanceAssets.HideEarTriangles(new byte[30],ranges),"Malformed ear geometry ranges accepted");
byte[] MaterialFixture(string shaderName,bool diffuse)
{
    byte[] path=Encoding.ASCII.GetBytes("chara/test.tex\0"),name=Encoding.ASCII.GetBytes(shaderName+'\0');
    using var stream=new MemoryStream();using var writer=new BinaryWriter(stream,Encoding.UTF8,true);
    writer.Write(0x01000003u);writer.Write((ushort)0);writer.Write((ushort)0);writer.Write((ushort)(path.Length+name.Length));writer.Write((ushort)path.Length);
    writer.Write(new byte[]{1,0,0,0});writer.Write(0u);writer.Write(path);writer.Write(name);
    writer.Write((ushort)0);writer.Write((ushort)0);writer.Write((ushort)0);writer.Write((ushort)1);writer.Write(0u);
    writer.Write(diffuse?0x115306beu:0x0c5ec1f1u);writer.Write(0u);writer.Write(0u);
    byte[] bytes=stream.ToArray();BitConverter.GetBytes((ushort)bytes.Length).CopyTo(bytes,4);return bytes;
}
var shader=new OverlayDefinition{Id="marks",Name="Marks",Method=OverlayMethod.Shader,Colors=new(){["Hair"]="Hair",["Highlights"]="Highlights",["Sun"]="#956556"}};
Check(shader.ResolveColor(new(){Color="Hair"}).W==1,"Hair binding lost");
Check(shader.ResolveColor(new(){Color="Highlights"}).W==2,"Highlight binding lost");
Check(shader.ResolveColor(new(){Color="Custom",Custom="#FFFFFF"})==new Vector4(1,1,1,0),"Custom color is not independent");
Reject(()=>shader.ResolveColor(new(){Color="Custom",Custom="invalid"}),"Invalid custom colour accepted");
var classic=new OverlayDefinition{Method=OverlayMethod.Texture,Name="Classic",Colors=new(){["Preset"]="#956556"}};
var multi=new OverlayDefinition{Id="multi",Name="Two inks",Method=OverlayMethod.Shader,Colors=new(){["Original"]="#FF0000"},ColorChannels=["Primary","Secondary"],CustomDefaults=["#FF0000","#00FF00"]};
var multiChoice=new OverlayChoice{Enabled=true,Color="Custom",Custom="#FF0000",CustomColors=["#00FF00"]};
byte[] region=Encoding.ASCII.GetBytes("AFR1").Concat(BitConverter.GetBytes((ushort)2)).Concat(BitConverter.GetBytes((ushort)1)).Concat(new byte[]{255,0,0,0,0,255,0,0}).ToArray();
byte[] twoInk=OverlayPalette.Custom(region,multi,multiChoice);
byte[] edgePalette=Encoding.ASCII.GetBytes("AFI1").Concat(BitConverter.GetBytes((ushort)2)).Concat(BitConverter.GetBytes((ushort)1)).Concat(new byte[]{255,255,255,255,0,0,0,0}).ToArray();
byte[] edgeTex=OverlayPalette.Preset(edgePalette);int edgeMip=BitConverter.ToInt32(edgeTex,32);
Check(edgeTex[edgeMip+3]==128&&Enumerable.Range(0,3).All(c=>edgeTex[edgeMip+c]==edgeTex[edgeMip+3]),"Filtered palette does not recover white after dividing by coverage");
Check(edgeTex[80]==255&&edgeTex[84]==0&&edgeTex[87]==0,"Palette level zero lost premultiplied coverage");
Check(twoInk[82]==255&&twoInk[81]==0&&twoInk[86]==0&&twoInk[85]==255,"Custom ink regions collapsed to one colour");
multi.SetCustomColor(multiChoice,1,"#0000FF");byte[] changedInk=OverlayPalette.Custom(region,multi,multiChoice);
Check(changedInk[82]==255&&changedInk[84]==255&&changedInk[85]==0,"Secondary custom colour changed the primary region");
var legacyMulti=new OverlayChoice{Color="Custom",Custom="#123456"};Check(multi.CustomColor(legacyMulti,1)=="#123456","Old single-colour saved presets changed appearance");
Check(multi.NewChoice().CustomColors.SequenceEqual(new[]{"#00FF00"}),"New designs did not initialize their original secondary colours");
var multiIpc=new AetherPreset();WardrobeAppearance.Apply(multiIpc,new Dictionary<string,string>{{"appearance:overlay:multi:enabled","true"},{"appearance:overlay:multi:color","Custom"},{"appearance:overlay:multi:custom","#112233"},{"appearance:overlay:multi:custom:1","#445566"}},[multi]);
Check(multiIpc.Overlays["multi"].Custom=="#112233"&&multiIpc.Overlays["multi"].CustomColors.SequenceEqual(new[]{"#445566"}),"Wardrobe IPC lost an independently selected secondary ink colour");
var multiCopy=multiIpc.Copy();multiCopy.Overlays["multi"].CustomColors[0]="#ABCDEF";Check(multiIpc.Overlays["multi"].CustomColors[0]=="#445566","Preset copies share secondary colour storage");
Check(!classic.ColorChoices.Contains("Custom"),"Classic overlays offer custom colours");
Reject(()=>classic.ResolveColor(new(){Color="Custom"}),"Classic custom colour accepted");
Guid targetOne=Guid.NewGuid(),targetTwo=Guid.NewGuid();
Check(!AppearanceTarget.Includes([],targetOne),"Off enables appearance resources");
Check(AppearanceTarget.Includes([targetOne],targetOne)&&!AppearanceTarget.Includes([targetOne],targetTwo),"Collection choice leaks to other collections");
Check(AppearanceTarget.Includes([targetOne,targetTwo],targetTwo),"Multiple collection choice lost a target");
Check(!AppearanceTarget.Includes([targetOne],Guid.Empty),"Empty collection targeted");
var old=JsonSerializer.Deserialize<PresetBook>("{\"Items\":{},\"Assignments\":{}}")!;
Check(old.Miqote.Tails==AppearanceScope.Off&&old.Miqote.Ears==AppearanceScope.Off,"Old configuration enables appearance changes");
var preset=new AetherPreset{Overlays=new(){["marks"]=new(){Enabled=true,Color="Custom",Custom="#123456"}}};
Check(OverlayList.Rows(preset).SequenceEqual(new[]{"marks"})&&preset.OverlayOrder.Count==0,"Old enabled overlays were not migrated without mutating the preset");
var listDraft=preset.Copy();OverlayList.Add(listDraft);string pending=OverlayList.Rows(listDraft).Last();
Reject(()=>OverlayList.Validate(listDraft),"An empty overlay row can be applied");
OverlayList.Select(listDraft,pending,multi);OverlayList.Validate(listDraft);
Check(OverlayList.Rows(listDraft).SequenceEqual(new[]{"marks","multi"})&&listDraft.Overlays["multi"].Enabled,"Add/select overlay did not retain existing layers");
Reject(()=>OverlayList.Select(listDraft,"multi",shader),"Duplicate overlay selection accepted");
OverlayList.Move(listDraft,"multi",-1);Check(OverlayList.Rows(listDraft).SequenceEqual(new[]{"multi","marks"}),"Layer order was lost");
OverlayList.Remove(listDraft,"marks");Check(!listDraft.Overlays["marks"].Enabled&&listDraft.Overlays["marks"].Custom=="#123456","Removing a layer lost its saved colour");
Check(preset.OverlayOrder.Count==0&&preset.Overlays.Count==1&&preset.Overlays["marks"].Enabled,"Editing/discarding the layer list changed the original preset");
var copied=preset.Copy();copied.Overlays["marks"].Custom="#FFFFFF";Check(preset.Overlays["marks"].Custom=="#123456","Copy shares overlay colours");
var ipcTattoo=new OverlayDefinition{Id="ipcTattoo",Name="Tattoo",Method=OverlayMethod.Shader,Colors=new(){["Ink"]="#010203"}};
var ipcPreset=preset.Copy();var globals=new MiqoteOptions{Tails=AppearanceScope.Everyone,Ears=AppearanceScope.Self,HighlightTips=true};
Check(!WardrobeAppearance.RequiresBody(new Dictionary<string,string>{{WardrobeAppearance.Tips,"Off"},{"appearance:overlay:marks:enabled","true"},{"$race","4"}}),"Native overlays unnecessarily require the managed body");
Check(!WardrobeAppearance.RequiresBody(new Dictionary<string,string>{{"integration:aetherform.integration.aetherstripe","Highlights"}}),"A retired integration key still requires body management");
Check(WardrobeAppearance.RequiresBody(new Dictionary<string,string>{{"part:Chest","Medium"}}),"Body overrides lost body readiness validation");
string globalBefore=JsonSerializer.Serialize(globals),originalBefore=preset.Revision;
WardrobeAppearance.Apply(ipcPreset,new Dictionary<string,string>{["appearance:overlay:marks:enabled"]="true",["appearance:overlay:marks:color"]="Custom",["appearance:overlay:marks:custom"]="#AABBCC",["appearance:overlay:ipcTattoo:enabled"]="true",["appearance:overlay:ipcTattoo:color"]="Ink",[WardrobeAppearance.Tips]="Off"},[shader,ipcTattoo]);
Check(ipcPreset.Overlays["marks"].Custom=="#AABBCC"&&ipcPreset.Overlays["ipcTattoo"].Color=="Ink","Independent overlay choices lost over wardrobe contract");
Check(ipcPreset.HighlightTips==false&&preset.HighlightTips==null,"Ear-tip choice leaked into original preset");
Check(preset.Revision==originalBefore&&JsonSerializer.Serialize(globals)==globalBefore,"Preview staging changed live appearance or global scope");
Guid collectionA=Guid.NewGuid(),collectionB=Guid.NewGuid(),collectionC=Guid.NewGuid();Guid[] available=[collectionA,collectionB,collectionC];
var globalValues=new Dictionary<string,string>{{"Tails",JsonSerializer.Serialize(new[]{collectionA,collectionB})},{"Ears",JsonSerializer.Serialize(new[]{collectionC})},{"ReplacementEars","false"}};
var globalUpdate=WardrobeAppearance.GlobalUpdate(globals,globalBefore,globalValues,available);
Check(globalUpdate.TailCollections!.ToHashSet().SetEquals([collectionA,collectionB])&&globalUpdate.EarCollections!.SequenceEqual([collectionC])&&!globalUpdate.ReplacementEars&&globalUpdate.HighlightTips,"Global update lost multiple independent collection targets or legacy tip fallback");
Check(JsonSerializer.Serialize(globals)==globalBefore,"Preparing global update changed live settings before Apply");
Reject(()=>WardrobeAppearance.GlobalUpdate(globals,"stale revision",globalValues,available),"Stale global draft overwrote newer settings");
globalValues["Tails"]="Unknown";Reject(()=>WardrobeAppearance.GlobalUpdate(globals,globalBefore,globalValues,available),"Invalid collection encoding accepted");
globalValues["Tails"]=JsonSerializer.Serialize(new[]{Guid.NewGuid()});Reject(()=>WardrobeAppearance.GlobalUpdate(globals,globalBefore,globalValues,available),"Unknown collection accepted");
globalValues["Tails"]="[]";globalValues[WardrobeAppearance.Tips]="Highlights";Reject(()=>WardrobeAppearance.GlobalUpdate(globals,globalBefore,globalValues,available),"Global contract accepted per-preset tips");
Check(AppearanceTarget.Includes(globalUpdate.TailCollections,collectionA)&&AppearanceTarget.Includes(globalUpdate.TailCollections,collectionB)&&!AppearanceTarget.Includes(globalUpdate.TailCollections,collectionC),"Multiple collection targets leaked or lost selections");
var migrated=new MiqoteOptions{Tails=AppearanceScope.Self,Ears=AppearanceScope.Everyone};
Check(AppearanceTarget.Migrate(migrated,available,collectionA)&&migrated.TailCollections!.SequenceEqual([collectionA])&&migrated.EarCollections!.ToHashSet().SetEquals(available),"Legacy self/everyone migration lost collection targets");
Check(!AppearanceTarget.Migrate(migrated,[..available,Guid.NewGuid()],collectionB),"Migration changed an already saved collection selection");
var waiting=new MiqoteOptions{Tails=AppearanceScope.Self};AppearanceTarget.Migrate(waiting,available,Guid.Empty);
Check(waiting.TailCollections==null,"Offline migration silently cleared the legacy self target");
var roundtrip=JsonSerializer.Deserialize<AetherPreset>(JsonSerializer.Serialize(ipcPreset))!;
Check(roundtrip.HighlightTips==false&&roundtrip.Overlays["ipcTattoo"].Enabled,"Preset ear tips or tattoos did not survive restart");
WardrobeAppearance.Apply(ipcPreset,new Dictionary<string,string>{["appearance:overlay:marks:enabled"]="false"},[shader,ipcTattoo]);
Check(!ipcPreset.Overlays["marks"].Enabled&&ipcPreset.Overlays["ipcTattoo"].Enabled,"Disabling marks also disabled tattoos");
Reject(()=>WardrobeAppearance.Apply(ipcPreset,new Dictionary<string,string>{[WardrobeAppearance.Tips]="Red"},[shader,ipcTattoo]),"Extra ear-tip colours accepted");
Reject(()=>WardrobeAppearance.Apply(ipcPreset,new Dictionary<string,string>{["appearance:Tails"]="Everyone"},[shader,ipcTattoo]),"Preset contract accepted a global scope");
Reject(()=>WardrobeAppearance.Apply(ipcPreset,new Dictionary<string,string>{["appearance:overlay:unknown:enabled"]="true"},[shader,ipcTattoo]),"Unknown saved overlay silently applied");
Reject(()=>WardrobeAppearance.Apply(ipcPreset,new Dictionary<string,string>{["appearance:overlay:classic:color"]="Custom"},[new(){Id="classic",Name="Classic",Method=OverlayMethod.Texture,TextureOptions=new(){["Original"]=[]}}]),"Traditional overlay accepted custom through IPC");
Guid first=Guid.NewGuid(),second=Guid.NewGuid();
var listPreset=new AetherPreset{Overlays=new(){["marks"]=new(){Enabled=true,Color="Hair"}},OverlayOrder=["marks"]};
WardrobeAppearance.Apply(listPreset,new Dictionary<string,string>{{WardrobeAppearance.Order,"[\"ipcTattoo\",\"marks\"]"},{"appearance:overlay:marks:enabled","false"}},[shader,ipcTattoo]);
Check(listPreset.OverlayOrder.SequenceEqual(new[]{"ipcTattoo","marks"})&&listPreset.Overlays["ipcTattoo"].Enabled&&!listPreset.Overlays["marks"].Enabled,"Wardrobe order or disabled selected layer lost");
WardrobeAppearance.Apply(listPreset,new Dictionary<string,string>{{WardrobeAppearance.Order,"[]"},{"appearance:overlay:retired:custom","#ABCDEF"}},[shader,ipcTattoo]);
Check(listPreset.OverlayOrder.Count==0&&listPreset.Overlays.Values.All(c=>!c.Enabled),"Empty wardrobe list retained inherited overlays");
Reject(()=>WardrobeAppearance.Apply(listPreset,new Dictionary<string,string>{{WardrobeAppearance.Order,"[\"marks\",\"marks\"]"}},[shader,ipcTattoo]),"Duplicate wardrobe layers accepted");
Reject(()=>WardrobeAppearance.Apply(listPreset,new Dictionary<string,string>{{WardrobeAppearance.Order,"[\"unavailable\"]"}},[shader,ipcTattoo]),"Unavailable selected layer accepted");
Reject(()=>WardrobeAppearance.Apply(listPreset,new Dictionary<string,string>{{WardrobeAppearance.Order,"[bad"}},[shader,ipcTattoo]),"Malformed layer list accepted");
var before=new PresetBook{Items=new(){[preset.Id]=preset},Assignments=new(){[first]=preset.Id,[second]=preset.Id}};
var after=JsonSerializer.Deserialize<PresetBook>(JsonSerializer.Serialize(before))!;after.Items[preset.Id].Overlays["marks"].Custom="#FFFFFF";
Check(PresetPlan.Affected(before,after,[first,second]).Length==2,"Shared preset overlay change misses a collection");
Check(!PresetPlan.BodyChanged(before,after),"Overlay edit unnecessarily rebuilds body/refits");
after.Miqote.Tails=AppearanceScope.Everyone;Check(before.Miqote.Tails==AppearanceScope.Off,"Global scope staging changes applied settings");
byte[] Mask(params byte[] data) => Encoding.ASCII.GetBytes("AFM1").Concat(BitConverter.GetBytes((ushort)2)).Concat(BitConverter.GetBytes((ushort)2)).Concat(data).ToArray();
byte[] texture=AppearanceAssets.MaskTexture([Mask(255,255,255,255),Mask(0,64,128,255)]);
Check(texture[80]==0&&texture[81]==0&&texture[82]==255&&texture[83]==0,"Mask channels were reordered incorrectly");
int mip=BitConverter.ToInt32(texture,32);Check(texture[mip+2]==255&&texture[mip+1]==112&&texture[mip+3]==0,"Mip generation premultiplies mask channels by alpha");
Reject(()=>AppearanceAssets.MaskTexture([Mask(1,2,3,4),new byte[12]]),"Invalid mask accepted");
Reject(()=>AppearanceAssets.MaskTexture([new byte[3]]),"Truncated mask accepted");
byte[] narrow=Encoding.ASCII.GetBytes("AFM1").Concat(BitConverter.GetBytes((ushort)1)).Concat(BitConverter.GetBytes((ushort)2)).Concat(new byte[]{0,200}).ToArray();
byte[] resized=AppearanceAssets.MaskTexture([Mask(0,64,128,255),narrow]);
Check(resized[81]==0&&resized[85]==0&&resized[89]==200&&resized[93]==200,"Mixed-resolution mask coverage lost its normalized UV placement");
byte[] source=Encoding.ASCII.GetBytes("abcdef");
using var patch=new MemoryStream();using(var writer=new BinaryWriter(patch,Encoding.UTF8,true)){writer.Write(0x31504641u);writer.Write(7);writer.Write((byte)0);writer.Write(3);writer.Write(1);writer.Write((byte)1);writer.Write(4);writer.Write(Encoding.ASCII.GetBytes("WXYZ"));}
Check(Encoding.ASCII.GetString(AppearanceAssets.ApplyRecipe(source,patch.ToArray()))=="bcdWXYZ","Recipe reconstruction differs");
byte[] invalid=patch.ToArray();BitConverter.GetBytes(100).CopyTo(invalid,13);Reject(()=>AppearanceAssets.ApplyRecipe(source,invalid),"Out-of-bounds recipe accepted");
Console.WriteLine("Passed colour isolation, legacy/custom rules, scope targeting, old-config defaults, preset copy, mask mip integrity and recipe bounds checks.");

string cacheCheck=Path.Combine(Path.GetTempPath(),"aetherform-cache-check-"+Guid.NewGuid().ToString("N"));
try
{
    Directory.CreateDirectory(cacheCheck);
    byte[] content=Enumerable.Range(0,2*1024*1024).Select(i=>(byte)(i*31)).ToArray();
    string hash=AppearanceAssets.Hash(content),path=Path.Combine(cacheCheck,hash+".mtrl");
    // Competing foreground/background callers must only expose complete files.
    using var stopReader=new CancellationTokenSource();
    using var readerStarted=new ManualResetEventSlim();
    var reader=Task.Run(()=>
    {
        readerStarted.Set();
        while(!stopReader.IsCancellationRequested)
        {
            try
            {
                using var stream=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read|FileShare.Delete);
                Check(Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(stream))==hash,"Reader saw a partial generated material");
            }
            catch(FileNotFoundException) { }
        }
    });
    readerStarted.Wait();
    try { Parallel.For(0,32,_=>AppearanceAssets.EnsureFile(path,content,hash)); }
    finally { stopReader.Cancel();reader.GetAwaiter().GetResult(); }
    using(var penumbraReader=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read))
        AppearanceAssets.EnsureFile(path,content,hash); // Reuse without replacing an in-use file.
    File.WriteAllBytes(path,[1,2,3]);
    using(var oldReader=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read|FileShare.Delete))
    {
        AppearanceAssets.EnsureFile(path,content,hash);
        Check(oldReader.ReadByte()==1,"Atomic repair changed an already-open reader's file");
    }
    using var locked=new ManualResetEventSlim();
    using var release=new ManualResetEventSlim();
    var locker=Task.Run(()=>
    {
        using var handle=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.None);
        locked.Set();release.Wait();
    });
    locked.Wait();
    var unlock=Task.Run(()=>{Thread.Sleep(60);release.Set();});
    try { AppearanceAssets.EnsureFile(path,content,hash); }
    finally { release.Set();Task.WaitAll(locker,unlock); }
    using(var permanentLock=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.None))
    {
        bool failed=false;
        try { AppearanceAssets.EnsureFile(path,content,hash); }
        catch(IOException) { failed=true; }
        Check(failed,"Persistent lock was silently treated as successful generation");
    }
    Reject(()=>AppearanceAssets.EnsureFile(Path.Combine(cacheCheck,"invalid.mtrl"),[1],hash),"Corrupt cache content was published");
    Check(!File.Exists(Path.Combine(cacheCheck,"invalid.mtrl"))&&!Directory.EnumerateFiles(cacheCheck,"*.tmp").Any(),"Failed generation left an incomplete file");
    Check(AppearanceAssets.Hash(File.ReadAllBytes(path))==hash,"Cache contents changed after concurrent publication");
    Console.WriteLine("Passed concurrent material publication, active-reader reuse, atomic corrupt-file repair, transient sharing-lock retry and persistent-lock failure checks.");
}
finally { Directory.Delete(cacheCheck,true); }

if(args.Length==0)return;
string root=Path.Combine(Path.GetTempPath(),"aetherform-appearance-check-"+Guid.NewGuid().ToString("N"));
try
{
    var assets=new AppearanceAssets(args[0],root);
    byte[] native=args.Length==1?MaterialFixture("skin.shpk",true):File.ReadAllBytes(args[1]);
    byte[] nativeShader=args.Length==1?Encoding.ASCII.GetBytes("Routing test shader fixture"):File.ReadAllBytes(args[2]);
    if(args.Length==1)assets.Manifest.ShaderSourceHash=AppearanceAssets.Hash(nativeShader);
    uint[] ids=assets.Manifest.Parameters;
    byte[] modified=AppearanceMaterial.Overlay(native,"chara/aetherform/test.tex",assets.Manifest.Sampler,ids,[new(1,0,0,0),new(0,1,0,0),new(0,0,0,-1),new(0,0,0,-1)]);
    int U(byte[] b,int p)=>BitConverter.ToUInt16(b,p);
    int Header(byte[] b)=>16+4*(b[12]+b[13]+b[14])+U(b,8)+b[15]+U(b,6);
    int a=Header(native),b=Header(modified);
    Check(modified[12]==native[12]+1&&U(modified,4)==modified.Length,"Material texture/header counts corrupted");
    Check(U(modified,b)==U(native,a)+64&&U(modified,b+4)==U(native,a+4)+4&&U(modified,b+6)==U(native,a+6)+1,"Material constant or sampler counts corrupted");
    Check(native.AsSpan(a+12,U(native,a+2)*8).SequenceEqual(modified.AsSpan(b+12,U(modified,b+2)*8)),"Native shading keys changed");
    Reject(()=>AppearanceMaterial.Overlay(modified,"chara/test.tex",assets.Manifest.Sampler,ids,new Vector4[4]),"Repeated shader application accepted");
    var clan=new Dictionary<string,OverlayChoice>{{"clan-marks",new(){Enabled=true,Color="Custom",Custom="#123456"}}};
    byte[]? Read(string game)=>game=="shader/sm5/shpk/skin.shpk"?nativeShader:native;
    var rendered=assets.Overlays(clan,Read);
    // A real Bibo body-hair material is an optional local regression fixture.
    // CI uses a skin fixture with the shader name changed to hair.shpk and its
    // diffuse sampler removed, reproducing the catalogue's unrelated target.
    byte[] hair=AppearanceMaterial.Shader(native,"hair.shpk");int hh=Header(hair),ss=hh+12+U(hair,hh+2)*8+U(hair,hh+4)*8;
    int diffuseIndex=Enumerable.Range(0,U(hair,hh+6)).Single(i=>BitConverter.ToUInt32(hair,ss+i*12)==0x115306be);
    int remove=ss+diffuseIndex*12;
    hair=hair.Take(remove).Concat(hair.Skip(remove+12)).ToArray();BitConverter.GetBytes((ushort)hair.Length).CopyTo(hair,4);BitConverter.GetBytes((ushort)(U(hair,hh+6)-1)).CopyTo(hair,hh+6);
    if(args.Length>3)hair=File.ReadAllBytes(args[3]);
    Check(!AppearanceMaterial.IsSkin(hair),"Body hair was classified as skin");
    Reject(()=>AppearanceMaterial.DiffusePath(hair),"Body-hair fixture unexpectedly has a diffuse sampler");
    const string hairRoute="chara/aetherform/test-body-hair.mtrl";
    assets.Manifest.MaterialCandidates=[..assets.Manifest.MaterialCandidates,hairRoute];
    var withHair=assets.Overlays(clan,game=>game==hairRoute?hair:Read(game));
    Check(!withHair.ContainsKey(hairRoute)&&withHair.Count==rendered.Count&&rendered.All(p=>withHair.GetValueOrDefault(p.Key)==p.Value),"Unrelated body hair aborted or changed valid skin overlays");
    Console.WriteLine("Passed mixed skin/body-hair candidate regression; body hair without a diffuse sampler is left untouched.");
    Check(rendered.ContainsKey("shader/sm5/shpk/aetherform_skin.shpk")&&!rendered.ContainsKey("shader/sm5/shpk/skin.shpk")&&rendered.Keys.Any(k=>k.EndsWith(".mtrl")),"Private skin shader was not isolated");
    Check(rendered.Where(p=>p.Key.EndsWith(".mtrl")).All(p=>AppearanceMaterial.ShaderName(File.ReadAllBytes(p.Value))=="aetherform_skin.shpk"),"Overlay references the wrong shader");
    var marked=assets.LegacyMaterials(rendered);
    Check(marked.Remove(AppearanceMaterial.LegacyPath,out var variant)&&File.Exists(variant)&&marked.Count>0&&marked.Keys.All(k=>k.Contains("/obj/body/")),"Legacy tattoo escaped the body");
    foreach(var (path,file) in marked)
    {
        var plain=File.ReadAllBytes(rendered[path]);var decal=File.ReadAllBytes(file);
        int h=Header(decal),last=h+12+8*(U(decal,h+2)+U(decal,h+4))+12*(U(decal,h+6)-1);
        Check(decal[12]==plain[12]+1&&BitConverter.ToUInt32(decal,last)==0x84a8d989&&AppearanceMaterial.ShaderName(decal)==AppearanceMaterial.LegacyShader&&decal[last+8]==plain[12]&&
            Encoding.ASCII.GetString(decal).Contains("chara/common/texture/decal_equip/_stigma.tex")&&
            !Encoding.ASCII.GetString(plain).Contains("_stigma.tex")&&AppearanceMaterial.WithLegacyDecal(decal)==null&&
            U(decal,h+4)==U(plain,Header(plain)+4),"Incorrect Legacy tattoo binding");
    }
    Check(AppearanceMaterial.WithLegacyDecal(native)==null,"Native material changed");
    var highlightRows=assets.Overlays(new(){{"clan-marks",new(){Enabled=true,Color="Highlights"}}},Read);
    float FirstMode(byte[] m)
    {
        int h=Header(m),cb=h+12+U(m,h+2)*8,vb=cb+U(m,h+4)*8+U(m,h+6)*12;
        for(int j=0;j<U(m,h+4);j++)if(BitConverter.ToUInt32(m,cb+j*8)==ids[0])return BitConverter.ToSingle(m,vb+U(m,cb+j*8+4)+12);
        throw new Exception("Missing overlay colour parameter");
    }
    Check(highlightRows.Keys.Any(k=>k.EndsWith(".mtrl")&&k.Contains("/obj/face/"))&&highlightRows.Where(p=>p.Key.EndsWith(".mtrl")&&p.Key.Contains("/obj/face/")).All(p=>FirstMode(File.ReadAllBytes(p.Value))==2),"Face Highlights did not retain Aetherstripe-linked colour mode");
    Check(highlightRows.Keys.Any(k=>k.EndsWith(".mtrl")&&k.Contains("/obj/body/"))&&highlightRows.Where(p=>p.Key.EndsWith(".mtrl")&&p.Key.Contains("/obj/body/")).All(p=>FirstMode(File.ReadAllBytes(p.Value))==2),"Body Highlights do not match the face linked colour mode");
    var tattoo=new OverlayDefinition{Id="tattoo-test",Name="Tattoo",Method=OverlayMethod.Shader,Colors=new(){["Ink"]="#102030"},Masks=new(assets.Manifest.Overlays[0].Masks)};
    assets.Manifest.Overlays.Add(tattoo);clan[tattoo.Id]=new(){Enabled=true,Color="Ink"};
    var combined=assets.Overlays(clan,Read);
    // Lightless indexes local replacements inside the Penumbra mod tree. Rebuild
    // a receiver's resources using only that indexed set, without sender config paths.
    string modRoot=Path.Combine(root,"penumbra"),bodyFolder=Path.Combine(modRoot,"AF");
    Directory.CreateDirectory(bodyFolder);byte[] originalMetadata=Encoding.UTF8.GetBytes("{\"Name\":\"Aetherform\"}");
    File.WriteAllBytes(Path.Combine(bodyFolder,"meta.json"),originalMetadata);
    var syncFiles=new SyncedResources();var published=syncFiles.Prepare(modRoot,"AF",root,combined);
    string prefix=Path.GetFullPath(modRoot)+Path.DirectorySeparatorChar;
    Check(combined.Values.All(path=>!path.StartsWith(prefix,StringComparison.OrdinalIgnoreCase)),"Sync regression fixture already lives in the mod tree");
    var receiver=published.Where(p=>Path.GetFullPath(p.Value).StartsWith(prefix,StringComparison.OrdinalIgnoreCase)).ToDictionary(p=>p.Key,p=>File.ReadAllBytes(p.Value));
    Check(receiver.Count==combined.Count&&receiver.ContainsKey(AppearanceMaterial.ShaderPath)&&!receiver.ContainsKey("shader/sm5/shpk/skin.shpk"),"Sync capture omitted generated files or the skin shader");
    foreach(var pair in combined)Check(receiver[pair.Key].SequenceEqual(File.ReadAllBytes(pair.Value)),"Sync publication changed resource bytes: "+pair.Key);
    foreach(var pair in receiver.Where(p=>p.Key.EndsWith(".mtrl")))
    {
        byte[] materialBytes=pair.Value;int table=16+4*(materialBytes[12]+materialBytes[13]+materialBytes[14]);
        for(int i=0;i<materialBytes[12];i++)
        {
            int at=table+U(materialBytes,16+i*4);string syncTexture=Encoding.UTF8.GetString(materialBytes,at,Array.IndexOf(materialBytes,(byte)0,at)-at);
            if(syncTexture.StartsWith("chara/aetherform/",StringComparison.Ordinal))Check(receiver.ContainsKey(syncTexture),"Remote skin material has a missing overlay texture: "+syncTexture);
        }
    }
    Check(File.ReadAllBytes(Path.Combine(bodyFolder,"meta.json")).SequenceEqual(originalMetadata),"Publishing resources rewrote installed body metadata");
    var written=published.Values.Distinct().ToDictionary(path=>path,File.GetLastWriteTimeUtc);
    var again=syncFiles.Prepare(modRoot,"AF",root,combined);Check(again.All(p=>published[p.Key]==p.Value)&&written.All(p=>File.GetLastWriteTimeUtc(p.Key)==p.Value),"Repeated publication changed paths or rewrote unchanged resources");
    string damaged=published.First().Value;File.WriteAllBytes(damaged,[1]);
    var repaired=syncFiles.Prepare(modRoot,"AF",root,combined);Check(File.ReadAllBytes(repaired.First().Value).SequenceEqual(receiver[repaired.First().Key]),"Damaged mirrored resource was not repaired");
    string secondRoot=Path.Combine(root,"moved-penumbra");Directory.CreateDirectory(Path.Combine(secondRoot,"AF"));File.WriteAllBytes(Path.Combine(secondRoot,"AF","meta.json"),originalMetadata);
    var moved=syncFiles.Prepare(secondRoot,"AF",root,combined);Check(moved.Values.All(p=>p.StartsWith(secondRoot+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase)),"Mod-directory change kept old sync paths");
    string foreign=Path.Combine(Path.GetTempPath(),"af-foreign-"+Guid.NewGuid().ToString("N")+".tex");
    Check(syncFiles.Prepare(modRoot,"AF",root,new Dictionary<string,string>{{"game.tex",foreign}})["game.tex"]==foreign,"Aetherform took ownership of another plugin's resource");
    var fallback=syncFiles.Prepare(modRoot,null,root,combined);Check(fallback.Values.All(p=>p.StartsWith(Path.Combine(modRoot,SyncedResources.FallbackDirectory)+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase)),"Overlay-only publication is outside Penumbra");
    Console.WriteLine("Passed receiver-only sync reconstruction: all materials, overlay textures and skin shader are indexed under the installed mod; bytes, metadata, cache repair and mod-directory changes verified.");
    Check(combined.Count==rendered.Count,"Second overlay replaced or duplicated material bindings");
    Check(combined.Any(p=>p.Key.EndsWith(".mtrl")&&rendered[p.Key]!=p.Value),"Tattoo did not get independent shader constants");
    Check(clan["clan-marks"].Custom=="#123456","Tattoo changed clan-mark colour");
    var reordered=assets.Overlays(clan,Read,[tattoo.Id,"clan-marks"]);
    Check(reordered.Any(p=>p.Key.EndsWith(".mtrl")&&combined[p.Key]!=p.Value),"Reordering overlays did not change shader layer bindings");
    Reject(()=>assets.Overlays(clan,_=>new byte[20]),"Unsupported game shader accepted");
    var fixedChoice=new Dictionary<string,OverlayChoice>{{"clan-marks",new(){Enabled=true,Color="Moon Two-tone"}}};
    var legacy=assets.Overlays(fixedChoice,Read);
    Check(legacy.ContainsKey(AppearanceMaterial.ShaderPath)&&!legacy.ContainsKey("shader/sm5/shpk/skin.shpk"),"Moon palette shader escaped isolation");
    var traditional=new OverlayDefinition{Id="legacy-test",Name="Traditional",Method=OverlayMethod.Texture,TextureOptions=new(){["Preset"]=new(){["chara/aetherform/test-legacy.tex"]=assets.Manifest.Tails.First(p=>p.Key.EndsWith(".tex")).Value}}};
    assets.Manifest.Overlays.Add(traditional);clan[traditional.Id]=new(){Enabled=true,Color="Preset"};
    var mixed=assets.Overlays(clan,Read);Check(mixed.ContainsKey("chara/aetherform/test-legacy.tex")&&mixed.ContainsKey(AppearanceMaterial.ShaderPath),"Traditional and shader overlays cannot coexist");
    Console.WriteLine("Passed real catalogue extraction/hashes, native material preservation, custom clan marks, simultaneous independently coloured tattoo layer, shader-version rejection and shader Moon palette rendering.");
}
finally
{
    if(!Path.GetFullPath(root).StartsWith(Path.GetFullPath(Path.GetTempPath())+"aetherform-appearance-check-",StringComparison.OrdinalIgnoreCase))throw new Exception("Unexpected test directory");
    if(Directory.Exists(root))Directory.Delete(root,true);
}
