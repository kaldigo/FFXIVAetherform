using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Collections;

// Invoke the real plugin Apply/Discard methods against a simulated Penumbra IPC boundary.
// No plugin constructor, installed configuration, game connection or native ImGui is used.
string pluginPath=Path.GetFullPath(args[0]);
AssemblyLoadContext.Default.Resolving+=(_,name)=>
{
    foreach(string folder in new[]{Path.GetDirectoryName(pluginPath)!,Environment.GetEnvironmentVariable("DALAMUD_HOME")??Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),"XIVLauncher/addon/Hooks/dev")})
    {string file=Path.Combine(folder,name.Name+".dll");if(File.Exists(file))return AssemblyLoadContext.Default.LoadFromAssemblyPath(file);}
    return null;
};
var assembly=AssemblyLoadContext.Default.LoadFromAssemblyPath(pluginPath);
const BindingFlags flags=BindingFlags.Public|BindingFlags.NonPublic|BindingFlags.Instance|BindingFlags.Static;
Type T(string name)=>assembly.GetType("Aetherform."+name,true)!;
object New(string name,params object?[] values)=>Activator.CreateInstance(T(name),flags,null,values,null)!;
object? Call(object target,string name,params object?[] values)
{try{return target.GetType().GetMethod(name,flags)!.Invoke(target,values);}catch(TargetInvocationException ex)when(ex.InnerException!=null){System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(ex.InnerException).Throw();throw;}}
object Get(object target,string name)=>target.GetType().GetProperty(name,flags)!.GetValue(target)!;
void Prop(object target,string name,object value)=>target.GetType().GetProperty(name,flags)!.SetValue(target,value);
void Field(object target,string name,object? value)=>target.GetType().GetField(name,flags)!.SetValue(target,value);
void Check(bool condition,string message){if(!condition)throw new Exception(message);}
string root=Path.Combine(Path.GetTempPath(),"af-preset-wiring-"+Guid.NewGuid().ToString("N"));Directory.CreateDirectory(root);
try
{
    string directory=Path.Combine(root,"AF");Directory.CreateDirectory(directory);string metadataPath=Path.Combine(directory,"meta.json");
    JsonObject Group(string name,string[] options)=>new(){["Name"]=name,["Type"]="Single",["DefaultSettings"]=0,["Options"]=new JsonArray(options.Select(o=>(JsonNode)new JsonObject{["Name"]=o,["Files"]=new JsonObject()}).ToArray())};
    var groups=new JsonArray(Group("Required Files",["Required"]));groups[0]!["Options"]![0]!["Files"]=new JsonObject{["game/mt_yafinger.mtrl"]="finger.mtrl",["game/mt_yatoe.mtrl"]="toe.mtrl"};
    foreach(string part in new[]{"Chest","Legs","Hands","Feet"})foreach(string outfit in new[]{"Smallclothes","Emperor's"})groups.Add(Group(part+" - "+outfit,part=="Chest"?["Yiggle - Medium","Yiggle - Large"]:part=="Legs"?["Yiggle - Medium - B","Yiggle - Large - B"]:["Yiggle - "+part]));
    foreach(var group in groups.OfType<JsonObject>().Where(g=>g["Name"]!.GetValue<string>().StartsWith("Chest - ")))
        foreach(var option in group["Options"]!.AsArray().OfType<JsonObject>())option["Files"]=new JsonObject{["chara/equipment/e"+(group["Name"]!.GetValue<string>().EndsWith("Smallclothes")?"0000":"0279")+"/model/c0201e"+(group["Name"]!.GetValue<string>().EndsWith("Smallclothes")?"0000":"0279")+"_top.mdl"]=option["Name"]!.GetValue<string>().Contains("Large")?"large.mdl":"medium.mdl"};
    File.WriteAllText(Path.Combine(directory,"large.mdl"),"unchanged large model");File.WriteAllText(Path.Combine(directory,"medium.mdl"),"unchanged medium model");
    groups.Add(Group("Pubes - Raen",["Shaven","Low Patch"]));groups.Add(Group("Viera Pubes",["Shaven","Low Patch"]));
    var metadata=new JsonObject{["Name"]="Aetherform",["Version"]="0.3.1",["Groups"]=groups,["DefaultData"]=new JsonObject{["Files"]=new JsonObject()}};
    var material=new byte[20+2176];BitConverter.GetBytes((ushort)2176).CopyTo(material,6);material[15]=4;BitConverter.GetBytes(0xCu).CopyTo(material,16);
    for(int i=0;i<32;i++)BitConverter.GetBytes(1u|((uint)(i%2)<<27)).CopyTo(material,20+2048+i*4);
    File.WriteAllBytes(Path.Combine(directory,"finger.mtrl"),material);File.WriteAllBytes(Path.Combine(directory,"toe.mtrl"),material);
    foreach(var group in groups.OfType<JsonObject>().Where(g=>g["Name"]!.GetValue<string>().Contains("Pubes")))
        foreach(var option in group["Options"]!.AsArray().OfType<JsonObject>())option["Files"]=new JsonObject{["hair/"+group["Name"]!.GetValue<string>()+".mtrl"]=option["Name"]!.GetValue<string>()+".mtrl"};
    var catalog=New("BodyConfiguration",metadata);var migration=Call(catalog,"Migrate",new Dictionary<string,List<string>>())!;var choices=(Dictionary<string,List<string>>)Get(migration,"Choices");
    var bank=New("PhysicsBank","",Path.Combine(root+"-private","physics"));var defaults=(int[])Get(bank,"Defaults");
    var book=New("PresetBook");var preset=Call(book,"Add","Everyday",null)!;Prop(preset,"Body",choices);Prop(preset,"Physics",defaults);Prop(book,"Migrated",true);
    const string stripe="aetherform.integration.aetherstripe",tuft="aetherform.integration.aethertuft";Call(preset,"Integration",stripe);Call(preset,"Integration",tuft);
    Guid presetId=(Guid)Get(preset,"Id"),a=Guid.NewGuid(),b=Guid.NewGuid();var assignments=(Dictionary<Guid,Guid?>)Get(book,"Assignments");assignments[a]=presetId;assignments[b]=presetId;

    T("BodySelection").GetMethod("EnsureReplacementOptions",flags)!.Invoke(null,[metadata]);File.WriteAllText(metadataPath,metadata.ToJsonString());
    // Exercise the exact writer from the reported PlaceRefit -> Write stack.
    void WriteRefit(string path,byte[] bytes)
    {
        try { T("EquipRefits").GetMethod("Write",flags)!.Invoke(null,[path,bytes]); }
        catch(TargetInvocationException ex)when(ex.InnerException!=null)
        {System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(ex.InnerException).Throw();throw;}
    }
    string writeFolder=Path.Combine(root,"refit-write-check"),writePath=Path.Combine(writeFolder,"meta.json");
    byte[] oldMeta=System.Text.Encoding.UTF8.GetBytes("{\"Name\":\"Before\"}"),newMeta=System.Text.Encoding.UTF8.GetBytes("{\"Name\":\"After\"}");
    WriteRefit(writePath,oldMeta);
    var unchangedTime=File.GetLastWriteTimeUtc(writePath);
    using(var reader=new FileStream(writePath,FileMode.Open,FileAccess.Read,FileShare.Read))
    {
        // Windows Move(overwrite) fails even though the bytes need no change.
        string oldStaging=writePath+".old.tmp";File.WriteAllBytes(oldStaging,oldMeta);bool reproduced=false;
        try {File.Move(oldStaging,writePath,true);}catch(Exception ex)when(ex is IOException or UnauthorizedAccessException){reproduced=true;}
        finally{File.Delete(oldStaging);}
        Check(reproduced,"Windows reader fixture did not reproduce the old overwrite failure.");
        WriteRefit(writePath,oldMeta);
        Check(File.GetLastWriteTimeUtc(writePath)==unchangedTime,"Unchanged in-use refit metadata was rewritten.");
    }
    using(var reader=new FileStream(writePath,FileMode.Open,FileAccess.Read,FileShare.Read|FileShare.Delete))
    {
        WriteRefit(writePath,newMeta);
        Check(reader.ReadByte()==oldMeta[0]&&File.ReadAllBytes(writePath).SequenceEqual(newMeta),"Atomic metadata replacement failed.");
        reader.Position=0;using var snapshot=new MemoryStream();reader.CopyTo(snapshot);
        Check(snapshot.ToArray().SequenceEqual(oldMeta),"Already-open reader saw partially replaced metadata.");
    }
    var lockedReader=new FileStream(writePath,FileMode.Open,FileAccess.Read,FileShare.Read);
    var unlock=Task.Run(()=>{Thread.Sleep(60);lockedReader.Dispose();});
    try{WriteRefit(writePath,oldMeta);}finally{lockedReader.Dispose();unlock.GetAwaiter().GetResult();}
    Check(File.ReadAllBytes(writePath).SequenceEqual(oldMeta),"Transient reader prevented metadata publication after release.");
    using(var reader=new FileStream(writePath,FileMode.Open,FileAccess.Read,FileShare.Read))
    {
        bool failed=false;
        try{WriteRefit(writePath,newMeta);}catch(IOException ex){failed=ex.Message.Contains(writePath)&&ex.InnerException!=null;}
        Check(failed&&File.ReadAllBytes(writePath).SequenceEqual(oldMeta),"Persistent lock was hidden or damaged the prior metadata.");
    }
    File.SetAttributes(writePath,FileAttributes.ReadOnly);
    try
    {
        bool failed=false;try{WriteRefit(writePath,newMeta);}catch(IOException ex){failed=ex.Message.Contains(writePath)&&ex.InnerException is UnauthorizedAccessException;}
        Check(failed,"Permanent access denial was hidden or lost its failing path.");
    }
    finally{File.SetAttributes(writePath,FileAttributes.Normal);}
    WriteRefit(writePath,newMeta);
    Parallel.For(0,16,_=>WriteRefit(writePath,newMeta));
    Check(!Directory.EnumerateFiles(writeFolder,"*.tmp").Any(),"Refit publication left staging files behind.");
    Console.WriteLine("Refit metadata overwrite regression reproduced; unchanged-reader reuse, atomic replacement, transient lock recovery, persistent lock/access-denied diagnostics and staging cleanup passed.");
    var state=new FakePenumbra(root,a,metadataPath);
    foreach(Guid id in new[]{a,b})state.Mods[(id,"AF")]=new(true,0,choices.Where(p=>!p.Key.StartsWith("Replace ")).ToDictionary(p=>p.Key,p=>p.Value.ToList()),false);
    state.Mods[(a,"Stripe")]=new(true,7,new(){{"Face and body mark color",["Hair"]}},false);
    state.Mods[(b,"Stripe")]=new(false,9,new(){{"Face and body mark color",["Hair"]}},true);
    Guid inheritedCollection=Guid.NewGuid();state.Mods[(inheritedCollection,"AF")]=new(true,3,new(choices),true);
    var originalInherited=state.Mods[(inheritedCollection,"AF")].Copy();
    var originalStripe=state.Mods.Where(p=>p.Key.Item2=="Stripe").ToDictionary(p=>p.Key,p=>p.Value.Copy());
    object api=DispatchProxy.Create(T("Plugin").GetField("pi",flags)!.FieldType,typeof(ApiProxy));((ApiProxy)api).State=state;
    var plugin=RuntimeHelpers.GetUninitializedObject(T("Plugin"));var profiles=New("Profiles");Prop(profiles,"Presets",book);
    foreach(var json in new[]{"{}","""{"BakeLocalSkin":false}""","""{"BakeLocalSkin":true}"""})
    {
        var migrated=JsonSerializer.Deserialize(json,T("Profiles"))!;
        Check((bool)Get(migrated,"BakeLocalSkin"),"Saved skin did not default to baking on upgrade.");
        Prop(migrated,"UseLegacyShader",true);
        var reloadedProfile=JsonSerializer.Deserialize(JsonSerializer.Serialize(migrated),T("Profiles"))!;
        Check(!(bool)Get(reloadedProfile,"BakeLocalSkin"),"Legacy shader preference lost after reload.");
    }
    Field(plugin,"pi",api);Field(plugin,"profiles",profiles);Field(plugin,"settings",Path.Combine(root,"profiles.json"));Field(plugin,"body","AF");Field(plugin,"bank",bank);Field(plugin,"bodyCatalog",catalog);Field(plugin,"bodyCatalogPath",metadataPath);
    Field(plugin,"collections",new Dictionary<Guid,string>{{a,"Default"},{b,"Pictures"}});Field(plugin,"selected",a);
    foreach(string name in new[]{"active","bodyActive","descriptors","serviceAccess","background","syncRevision","redrawQueue","appearanceJobs","appearanceVersions","waitingForAppearance","appearanceResources","bindingSources","nativeInputs","nativeJobs","wardrobeContexts","wardrobeErrors","liveLayers"})Field(plugin,name,Activator.CreateInstance(T("Plugin").GetField(name,flags)!.FieldType));
    string[] VisiblePages()=>((IEnumerable)Call(plugin,"Pages",Call(plugin,"AetherloomAvailable"))!).Cast<object>().Select(page=>(string)Get(page,"Id")).ToArray();
    var standalonePages=new[]{"body","details","overlays","physics","integrations","refits"};
    Check(VisiblePages().SequenceEqual(standalonePages),"Standalone editors missing");
    state.LoomLoaded=true;
    Check(VisiblePages().SequenceEqual(new[]{"refits"}),"Duplicate appearance editors with Aetherloom loaded");
    state.LoomLoaded=false;
    Check(VisiblePages().SequenceEqual(standalonePages),"Standalone editors did not return after unload");
    Field(plugin,"downloadLifetime",new CancellationTokenSource());
    Field(plugin,"log",DispatchProxy.Create(T("Plugin").GetField("log",flags)!.FieldType,typeof(SilentLog)));
    foreach(string field in new[]{"preparingBodies","preparedBodies","beforeStage","wardrobeSets",
        "wornPlans","preparedBooks","preparedFits","migratedSources","liveKeys","liveGear","standaloneKeys","preparedActive","pendingStandalone","pendingLive"})
        Field(plugin,field,Activator.CreateInstance(T("Plugin").GetField(field,flags)!.FieldType));
    var fits=RuntimeHelpers.GetUninitializedObject(T("EquipRefits"));Field(fits,"queue",New("RefitQueue"));Field(fits,"failures",New("RefitDeclines"));Field(fits,"defaults",new Dictionary<string,string>());Field(plugin,"fits",fits);
    foreach(var name in new[]{"collectionSettings","missingSizes"})
        Field(fits,name,Activator.CreateInstance(T("EquipRefits").GetField(name,flags)!.FieldType));
    Field(fits,"pi",api);Field(fits,"log",T("Plugin").GetField("log",flags)!.GetValue(plugin));
    {
        const string dir="AF Vanilla Fit c0201e0001_top";
        string folder=Path.Combine(root,dir);
        Directory.CreateDirectory(folder);
        var identity=new Guid(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(dir)).AsSpan(0,16));
        File.WriteAllText(Path.Combine(folder,"meta.json"),JsonSerializer.Serialize(new{Identifier=identity,
            Groups=new[]{new{Name="Sizes",Options=new[]{new{Name="Small"},new{Name="No fit"}}}}}));
        foreach(var id in state.Mods.Keys.Select(k=>k.Item1).Distinct().ToArray())
            state.Mods[(id,dir)]=new(false,3,new(){{"Sizes",["Small"]}},false);
        state.RefitOptions=["Small"];
        Check((bool)Call(fits,"ApplySettings",a,dir,"No fit",3)!&&state.Calls.Count(c=>c=="reload")==1&&
            state.Mods[(a,dir)].Enabled&&state.Mods[(a,dir)].Options["Sizes"].Single()=="No fit"&&
            !state.Mods[(b,dir)].Enabled&&state.Mods[(b,dir)].Options["Sizes"].Single()=="Small","Stale size registration was not repaired safely");
        Check(!(bool)Call(fits,"ApplySettings",b,dir,"Unknown",7)!&&!state.Mods[(b,dir)].Enabled&&
            state.Mods[(b,dir)].Priority==3&&state.Calls.Count(c=>c=="reload")==1,"Absent option changed the mod");
        Field(fits,"synced","prior");
        Call(fits,"RetryMissingSizes",Environment.TickCount64+10000);
        Check((string)T("EquipRefits").GetField("synced",flags)!.GetValue(fits)! =="","Retry did not invalidate selection");
        state.RefitOptions=["Small","No fit","Unknown"];
        Check((bool)Call(fits,"ApplySettings",b,dir,"Unknown",7)!&&state.Mods[(b,dir)].Enabled,"Late option did not recover");
        state.RefitOptions=null;
        foreach(var k in state.Mods.Keys.Where(k=>k.Item2==dir).ToArray())state.Mods.Remove(k);
        state.Calls.Clear();
        Console.WriteLine("Missing refit option recovery, retained settings, isolated rejection and delayed retry passed.");
    }
    var declined=New("RefitDeclines");Field(fits,"failures",declined);
    long attempt=(long)Get(declined,"Generation");Call(declined,"Add","shape/runtime/source",attempt);
    Check((bool)Get(fits,"HasDeclined")&&(bool)Call(declined,"Contains","shape/runtime/source")!,"Declined refit was not remembered");
    Check(!(bool)Call(declined,"Contains","new-shape/runtime/source")!,"A declined shape blocks different inputs");
    Field(fits,"committed","failed snapshot");Field(fits,"synced","old snapshot");
    using(var pendingSolve=new CancellationTokenSource())
    {
        Field(fits,"jobStop",pendingSolve);Call(fits,"Reset");
        Check(pendingSolve.IsCancellationRequested&&!(bool)Get(fits,"HasDeclined")&&((string)T("EquipRefits").GetField("committed",flags)!.GetValue(fits)!)=="","Retry did not cancel stale work and clear the committed snapshot/declines");
        Field(fits,"jobStop",null);
    }
    Call(declined,"Add","shape/runtime/source",attempt);
    Check(!(bool)Call(declined,"Contains","shape/runtime/source")!,"Cancelled worker restored a cleared decline");
    Call(declined,"Add","shape/runtime/source",(long)Get(declined,"Generation"));
    Check((bool)Get(fits,"HasDeclined"),"A fresh unsafe result bypassed decline tracking");Call(fits,"Reset");
    Console.WriteLine("Declined refits can be retried without restart; reset cancels stale solves and late failures cannot reinstate the blocker.");
    var objectTableType=T("Plugin").GetField("objects",flags)!.FieldType;
    var objectTable=DispatchProxy.Create(objectTableType,typeof(TestObjects));
    var actorType=objectTableType.GetInterfaces().Single(t=>t.IsGenericType&&t.GetGenericTypeDefinition()==typeof(IEnumerable<>)).GetGenericArguments()[0];
    ((TestObjects)objectTable).Actor=DispatchProxy.Create(actorType,typeof(TestActor));Field(plugin,"objects",objectTable);
    // Reproduce the installed Penumbra's shorter-group-list bug with old saved indices.
    state.RequireDetachedReload=true;
    Call(plugin,"ReloadBody");
    Check(state.Mods[(inheritedCollection,"AF")].Same(originalInherited),"Reload changed an inherited collection's effective settings or left it explicit.");
    state.FailReload=true;bool reloadRejected=false;
    try{Call(plugin,"ReloadBody");}catch(IOException){reloadRejected=true;}
    Check(reloadRejected&&state.Mods[(inheritedCollection,"AF")].Same(originalInherited),"Failed reload did not restore collection inheritance.");
    Call(plugin,"ConvertBodyLayout",root,true);Call(plugin,"LoadBodyChoices",root);
    Check(JsonNode.Parse(File.ReadAllBytes(metadataPath))!["Groups"]!.AsArray().Count==0&&JsonNode.Parse(File.ReadAllBytes(metadataPath))!["PageNames"]==null,"Penumbra settings pages were not removed.");
    Check(File.Exists(Path.Combine(directory,"aetherform-settings.json")),"Mod-local settings JSON was not created.");
    Call(fits,"ReadChoices",directory);
    var refitTargets=(Dictionary<string,Dictionary<string,string>>)fits.GetType().GetField("choices",flags)!.GetValue(fits)!;
    Check(refitTargets["_top"]["Yiggle - Large"].EndsWith("large.mdl"),"Refits lost their body-model targets when native settings pages were removed.");
    var pageFreeMetadata=File.ReadAllBytes(metadataPath);
    long MetadataReads()=>(long)T("Plugin").GetField("metadataReads",flags)!.GetValue(plugin)!;
    var reads=MetadataReads();
    for(int n=0;n<20;n++)Call(plugin,"LoadBodyChoices",root);
    Check(reads==MetadataReads(),"Unchanged body metadata was parsed again.");
    Call(plugin,"DiscardPreset");
    object Editing()=>Get(plugin,"Editing");
    void Drain()
    {
        var pending=(HashSet<Guid>)T("Plugin").GetField("preparingBodies",flags)!.GetValue(plugin)!;
        for(int attempt=0;pending.Count>0 && attempt<500;attempt++)
        {
            Thread.Sleep(10);
            if(T("Plugin").GetField("stagedPreset",flags)!.GetValue(plugin)!=null)Call(plugin,"ResumePreset");
            else foreach(var id in pending.ToArray())Call(plugin,"Sync",id,false);
        }
        Check(pending.Count==0,"Body publication did not complete.");
        Field(T("Plugin").GetField("redrawQueue",flags)!.GetValue(plugin)!,"after",0L);
        Call(plugin,"FlushRedraws");
    }
    void Apply(){Call(plugin,"ApplyPresets");Drain();}
    void ResetCalls()=>state.Calls.Clear();
    int Count(string label)=>state.Calls.Count(c=>c==label);
    // Use the real collection publisher with a resolved V4 fixture. The test host
    // has neither a local player nor game data for the external shape runtime.
    Field(plugin,"currentLayout",(Func<string>)(()=>"female"));
    const string motionPath="chara/human/c0801/skeleton/base/b0001/phy_c0801b0001.phyb";
    foreach(string style in new[]{"Natural","Soft"})File.WriteAllText(Path.Combine(directory,style+".phyb"),style);
    Field(plugin,"resolveShape",(Func<object,string,Dictionary<string,string>>)((preset,layout)=>
    {
        var shape=(Dictionary<string,string>)Get(preset,"Shapes");
        return new(){
            // V4 surfaces include undyed materials at the same paths as custom nail paint.
            ["game/mt_yafinger.mtrl"]=Path.Combine(directory,"finger.mtrl"),
            ["game/mt_yatoe.mtrl"]=Path.Combine(directory,"toe.mtrl"),
            [motionPath]=Path.Combine(directory,shape.GetValueOrDefault("shape:f:butt","Natural")+".phyb"),
            ["chara/equipment/e0000/model/c0201e0000_top.mdl"]=Path.Combine(directory,shape.GetValueOrDefault("shape:f:breast:size","M")=="L"?"large.mdl":"medium.mdl")
        };
    }));
    Call(plugin,"Sync",a,false);Call(plugin,"Sync",b,false);Drain();
    ((Dictionary<string,string>)Get(Editing(),"Shapes"))["shape:f:butt"]="Soft";ResetCalls();Apply();
    Check(Count("reload")==0&&Count("option:AF")==0&&Count("enable:AF")==0&&Count("physics-add")==2&&Count("body-add")==0&&Count("redraw")==1,"Physics-only Apply touched the body or missed shared collections.");
    Check((long)Call(plugin,"GetSyncRevision")!<0,"AF exposed player state during redraw");
    var revision=T("Plugin").GetField("syncRevision",flags)!.GetValue(plugin)!;
    Call(revision,"Tick");Call(revision,"Tick");
    Check((long)Call(plugin,"GetSyncRevision")!>0,"AF did not release the committed revision");
    Check(new[]{a,b}.All(id=>state.Paths[id][motionPath].EndsWith("Soft.phyb")),"Wrong regional physics published.");
    ((Dictionary<string,string>)Get(Editing(),"Shapes"))["shape:f:breast:size"]="L";ResetCalls();Apply();
    Check(Count("reload")==0&&Count("option:AF")==0&&new[]{a,b}.All(id=>state.Paths[id]["chara/equipment/e0000/model/c0201e0000_top.mdl"].EndsWith("large.mdl")),"Body Apply reloaded the mod or failed to apply the selected files per collection.");
    Check(File.ReadAllBytes(metadataPath).SequenceEqual(pageFreeMetadata),"Ordinary settings edits rewrote body metadata.");
    var editedChoices=(Dictionary<string,List<string>>)Get(Editing(),"Body");editedChoices["Pubes - Raen"]=["Low Patch"];editedChoices["Viera Pubes"]=["Shaven"];Apply();
    Check(new[]{a,b}.All(id=>state.Paths[id]["hair/Pubes - Raen.mtrl"].EndsWith("Low Patch.mtrl")&&state.Paths[id]["hair/Viera Pubes.mtrl"].EndsWith("Shaven.mtrl")),"Race-specific body-hair choices were coupled during Apply.");
    Prop(Get(Editing(),"Nails"),"Finger1","#FF0000");ResetCalls();Apply();
    Check(Count("reload")==0&&Count("body-add")==2&&Count("physics-add")==0&&File.ReadAllBytes(metadataPath).SequenceEqual(pageFreeMetadata),"Nail colors reloaded body metadata or rebuilt physics.");
    byte[] colored=File.ReadAllBytes(state.Paths[a]["game/mt_yafinger.mtrl"]);
    Check((float)BitConverter.ToHalf(colored,20)==1&&(float)BitConverter.ToHalf(colored,22)==0,"Nail color picker did not reach the resolved material.");
    var integration=Call(Editing(),"Integration",stripe)!;Prop(integration,"Managed",true);Prop(integration,"Enabled",true);Prop(integration,"ModIdentity","stripe-instance");Prop(integration,"Choice","Highlights");ResetCalls();Apply();
    Check(state.Mods[(a,"Stripe")].Same(originalStripe[(a,"Stripe")])&&state.Mods[(b,"Stripe")].Same(originalStripe[(b,"Stripe")]),"Saved legacy choices still change standalone mods.");
    Check(!state.Calls.Any(c=>c.Contains("Stripe",StringComparison.Ordinal)),"Preset Apply still calls standalone integration management.");
    string legacyBefore=JsonSerializer.Serialize(Get(Editing(),"Integrations"));
    var legacyWardrobe=Call(plugin,"WardrobePreset",a,new Dictionary<string,string>{{"integration:"+stripe,"Sun Dark"},{"integration:"+tuft,"Highlights"}})!;
    Check(JsonSerializer.Serialize(Get(legacyWardrobe,"Integrations"))==legacyBefore,"Old wardrobe keys still select standalone integration options.");
    var beforeRecord=File.ReadAllBytes(Path.Combine(directory,"aetherform-settings.json"));var beforeMetadata=File.ReadAllBytes(metadataPath);string beforeBook=JsonSerializer.Serialize(Get(profiles,"Presets"));var beforeMods=state.Mods.ToDictionary(p=>p.Key,p=>p.Value.Copy());
    ((Dictionary<string,string>)Get(Editing(),"Shapes"))["shape:f:breast:size"]="M";state.FailCollection=b;bool rejected=false;
    try{Apply();}catch(InvalidOperationException){rejected=true;}
    Check(rejected&&File.ReadAllBytes(Path.Combine(directory,"aetherform-settings.json")).SequenceEqual(beforeRecord)&&File.ReadAllBytes(metadataPath).SequenceEqual(beforeMetadata)&&JsonSerializer.Serialize(Get(profiles,"Presets"))==beforeBook&&beforeMods.All(p=>state.Mods[p.Key].Same(p.Value)),"A rejected Apply did not restore metadata, preset settings and every affected mod.");
    state.FailCollection=b;state.RejectRestore=true;rejected=false;
    try{Apply();}catch(InvalidOperationException ex){rejected=ex.Message.Contains("error 5");}
    Check(rejected&&!state.RejectRestore&&JsonSerializer.Serialize(Get(profiles,"Presets"))==beforeBook&&
        new[]{a,b}.All(id=>state.Paths[id]["chara/equipment/e0000/model/c0201e0000_top.mdl"].EndsWith("large.mdl")),
        "Recovery failure interrupted rollback or replaced the primary exception.");
    Call(plugin,"DiscardPreset");Check(Get(Editing(),"Shapes") is Dictionary<string,string> restored&&restored["shape:f:breast:size"]=="L","Discard kept rejected edits.");
    var editedBook=T("Plugin").GetField("editBook",flags)!.GetValue(plugin)!;((Dictionary<Guid,Guid?>)Get(editedBook,"Assignments"))[a]=null;ResetCalls();
    string settingsFile=Path.Combine(directory,"aetherform-settings.json");
    bool PendingSettings()=>(bool)T("Plugin").GetField("waitingForSettings",flags)!.GetValue(plugin)!;
    using(var reader=new FileStream(settingsFile,FileMode.Open,FileAccess.Read,FileShare.Read))
    {
        Check(Call(plugin,"ApplyPresets")!.ToString()=="Preparing"&&PendingSettings(),"A locked preset was not deferred.");
        Call(plugin,"ResumePreset");
        Check(PendingSettings()&&state.Mods[(a,"AF")].Enabled&&Count("physics-remove")==0&&Count("redraw")==0&&
            JsonSerializer.Serialize(Get(profiles,"Presets"))==beforeBook&&File.ReadAllBytes(settingsFile).SequenceEqual(beforeRecord),
            "A retry leaked a partial collection change.");
        Field(plugin,"stageDeadline",Environment.TickCount64-1);
        Call(plugin,"ResumePreset");
        Check(!PendingSettings()&&(int)Get(plugin,"Changes")>0&&state.Mods[(a,"AF")].Enabled,"Settings timeout lost the draft or committed its changes.");
        Check(Call(plugin,"ApplyPresets")!.ToString()=="Preparing"&&PendingSettings(),"Retry after timeout failed.");
        ((Dictionary<Guid,Guid?>)Get(editedBook,"Assignments"))[a]=presetId;
        Call(plugin,"ResumePreset");
        Check(!PendingSettings()&&state.Mods[(a,"AF")].Enabled,"An obsolete staged edit survived a draft change.");
        ((Dictionary<Guid,Guid?>)Get(editedBook,"Assignments"))[a]=null;
        Check(Call(plugin,"ApplyPresets")!.ToString()=="Preparing"&&PendingSettings(),"New draft did not wait for settings.");
    }
    Field(plugin,"cachedCatalogue",null);
    using(var exclusive=new FileStream(settingsFile,FileMode.Open,FileAccess.ReadWrite,FileShare.None))
    {
        Call(plugin,"ResumePreset");
        Check(PendingSettings()&&state.Mods[(a,"AF")].Enabled,"An exclusive writer broke a cold catalogue retry.");
    }
    Call(plugin,"ResumePreset");Drain();
    Check(!PendingSettings()&&(int)Get(plugin,"Changes")==0&&!File.ReadAllBytes(settingsFile).SequenceEqual(beforeRecord),"Deferred preset did not publish after unlock.");
    Console.WriteLine("Settings lock held across Apply and retry, timeout retained the draft, superseded changes cancelled, unlock committed once.");
    Check(!state.Mods[(a,"AF")].Enabled&&state.Mods[(b,"AF")].Enabled&&Count("physics-remove")==1&&((HashSet<Guid>)Get(profiles,"RefitDisabled")).Contains(a),"Disabled collection did not stop its body, physics and refits independently.");
    Check(File.ReadAllBytes(Path.Combine(directory,"finger.mtrl")).SequenceEqual(material),"Apply changed a source material.");
    var switchBook=T("Plugin").GetField("editBook",flags)!.GetValue(plugin)!;
    var originalId=(Guid)Get(Editing(),"Id");
    var targetId=(Guid)Get(Call(switchBook,"Add","Switch target",Editing())!,"Id");
    Call(plugin,"SelectPreset",originalId);
    Prop(Get(Editing(),"Nails"),"Finger1","#123ABC");
    var switchResult=Call(plugin,"ApplyAndSwitch",targetId)!.ToString();
    Check(switchResult=="Preparing"&&(Guid)Get(Editing(),"Id")==originalId,"Switched before publication");
    Drain();
    Check((Guid)Get(Editing(),"Id")==targetId,"Successful publication did not finish the requested switch");
    Call(plugin,"SelectPreset",originalId);
    Console.WriteLine("Apply and switch waited for staged body publication.");
    // Exercise the real global contract and source suspension used by native
    // wardrobe previews. No renderer or game assets are needed at this boundary.
    Field(plugin,"appearance",RuntimeHelpers.GetUninitializedObject(T("AppearanceAssets")));
    string globalsJson=(string)Call(plugin,"AppearanceGlobals")!;
    var globalSnapshot=JsonNode.Parse(globalsJson)!;string globalRevision=globalSnapshot["Revision"]!.GetValue<string>();
    string globalValues=JsonSerializer.Serialize(new Dictionary<string,string>{{"Tails",JsonSerializer.Serialize(new[]{a,b})},{"Ears",JsonSerializer.Serialize(new[]{b})},{"ReplacementEars","true"}});
    ResetCalls();
    Check(((string)Call(plugin,"ApplyAppearanceGlobals","stale",globalValues)!).Length>0&&(string)Call(plugin,"AppearanceGlobals")! == globalsJson,"Stale global settings changed native state.");
    Check((string)Call(plugin,"ApplyAppearanceGlobals",globalRevision,globalValues)! == ""&&state.Calls.Count==0,"Global Apply edited source mods instead of leaving rendering to the appearance service.");
    var updatedGlobals=JsonNode.Parse((string)Call(plugin,"AppearanceGlobals")!)!;
    Check(JsonSerializer.Deserialize<Guid[]>(updatedGlobals["Tails"]!.GetValue<string>())!.ToHashSet().SetEquals([a,b])&&JsonSerializer.Deserialize<Guid[]>(updatedGlobals["Ears"]!.GetValue<string>())!.SequenceEqual([b]),"Multiple collection targets were not independent.");
    var collectionNames=(Dictionary<Guid,string>)T("Plugin").GetField("collections",flags)!.GetValue(plugin)!;
    string originalName=collectionNames[a];collectionNames[a]="Renamed character collection";
    var renamedGlobals=JsonNode.Parse((string)Call(plugin,"AppearanceGlobals")!)!;
    Check(renamedGlobals["Revision"]!.GetValue<string>()==updatedGlobals["Revision"]!.GetValue<string>()&&renamedGlobals["Tails"]!.GetValue<string>()==updatedGlobals["Tails"]!.GetValue<string>()&&renamedGlobals["Collections"]!.AsArray().Any(row=>row!["Name"]!.GetValue<string>()=="Renamed character collection"),"Renaming a collection lost its saved IDs or failed to update its display name.");
    collectionNames[a]=originalName;
    Prop(Get(Editing(),"Nails"),"Finger1","#000001");
    Check(((string)Call(plugin,"ApplyAppearanceGlobals",updatedGlobals["Revision"]!.GetValue<string>(),globalValues)!).Contains("pending"),"Global IPC overwrote an Aetherform draft.");
    Call(plugin,"DiscardPreset");
    string savedGlobals=(string)Call(plugin,"AppearanceGlobals")!;
    var catalogueManifest=New("AppearanceManifest");var catalogueDefinition=New("OverlayDefinition");
    Prop(catalogueDefinition,"Id","contract-marks");Prop(catalogueDefinition,"Name","Contract marks");Prop(catalogueDefinition,"Method",Enum.Parse(T("OverlayMethod"),"Shader"));
    Prop(catalogueDefinition,"Colors",new Dictionary<string,string>{{"Hair","Hair"}});Prop(catalogueDefinition,"ColorChannels",new[]{"Primary","Secondary"});Prop(catalogueDefinition,"CustomDefaults",new[]{"#010203","#040506"});
    ((IList)Get(catalogueManifest,"Overlays")).Add(catalogueDefinition);
    var catalogueAssets=RuntimeHelpers.GetUninitializedObject(T("AppearanceAssets"));Field(catalogueAssets,"<Manifest>k__BackingField",catalogueManifest);Field(plugin,"appearance",catalogueAssets);
    var skinPreset=New("AetherPreset");var skinChoice=New("OverlayChoice");Prop(skinChoice,"Enabled",true);
    ((IDictionary)Get(skinPreset,"Overlays"))["contract-marks"]=skinChoice;
    Check(Call(plugin,"BakeLook",a,skinPreset,null,true)==null,"Preview should use the shader.");
    Check(Call(plugin,"BakeLook",b,skinPreset,null,false)==null,"Another collection should use the shader.");
    Check(JsonNode.Parse((string)Call(plugin,"AppearanceCapabilities")!)!["SkinBaking"]!.GetValue<bool>(),"Missing default bake capability.");
    Prop(profiles,"UseLegacyShader",true);
    Check(Call(plugin,"BakeLook",a,skinPreset,null,false)==null,"Legacy shader should bypass baking.");
    Prop(profiles,"UseLegacyShader",false);
    string catalogueState="""{"appearance:overlay-order":"[\"contract-marks\"]","appearance:overlay:contract-marks:enabled":"false"}""";
    {
        var startupBook=Activator.CreateInstance(T("AppearanceBook"))!;
        var startupGroups=(string[])T("AppearanceBook").GetField("Groups",flags|BindingFlags.Static)!.GetValue(null)!;
        var original=state.Mods[(a,"AF")];
        state.Mods[(a,"AF")]=new(true,0,new(){{"Body source",["Prepared"]}},false);
        ((IDictionary)Get(startupBook,"Plans"))["current"]=startupGroups.Select(_=>"Off").ToArray();
        ((IDictionary)Get(startupBook,"Requests"))["current"]=JsonSerializer.Deserialize<Dictionary<string,string>>(catalogueState)!;
        var enabled=(HashSet<Guid>)T("Plugin").GetField("preparedActive",flags)!.GetValue(plugin)!;
        var startupFits=(IDictionary)T("Plugin").GetField("preparedFits",flags)!.GetValue(plugin)!;
        enabled.Add(a);
        Field(plugin,"appearance",null);
        Check(!(bool)Call(plugin,"RestorePreparedFit",a,startupBook)!&&!startupFits.Contains(a),"Loading assets accepted a fallback fit");
        Field(plugin,"appearance",catalogueAssets);
        Check((bool)Call(plugin,"RestorePreparedFit",a,startupBook)!&&startupFits.Contains(a),"Ready catalogue did not restore saved fit");
        enabled.Remove(a);startupFits.Remove(a);state.Mods[(a,"AF")]=original;
        Console.WriteLine("Prepared fit deferred during asset loading and restored after readiness.");
    }
    var catalogueReply=JsonNode.Parse((string)Call(plugin,"WardrobeOverlayCatalogue",catalogueState)!)!;
    Check(catalogueReply["Definitions"]!.AsArray().Single()!["Channels"]!.AsArray().Count==2&&catalogueReply["Rows"]!.AsArray().Single()!["Enabled"]!.GetValue<bool>()==false,"Native catalogue lost ink metadata or disabled selected rows.");
    var returnedLayer=catalogueReply["Rows"]!.AsArray().Single()!;
    Check(returnedLayer["Id"]!.GetValue<string>()=="contract-marks"&&returnedLayer["CustomColors"]!.AsArray().Select(c=>c!.GetValue<string>()).SequenceEqual(new[]{"#010203","#040506"}),"Disabled selected layer lost its saved position or secondary ink.");
    var emptyCatalogue=JsonNode.Parse((string)Call(plugin,"WardrobeOverlayCatalogue","""{"appearance:overlay-order":"[]","appearance:overlay:contract-marks:enabled":"false","appearance:overlay:contract-marks:custom":"#ABCDEF"}""")!)!;
    Check(emptyCatalogue["Rows"]!.AsArray().Count==0,"Removed colour history reappeared as a selected layer.");
    Check((string)Call(plugin,"AppearanceGlobals")! == savedGlobals,"Reading the wardrobe catalogue changed global scopes.");
    var invalidReply=JsonNode.Parse((string)Call(plugin,"WardrobeOverlayCatalogue","""{"appearance:overlay-order":"[\"missing\"]"}""")!)!;
    Check(invalidReply["Definitions"]!.AsArray().Count==1&&!string.IsNullOrEmpty(invalidReply["Status"]!.GetValue<string>()),"Invalid selection hid the catalogue or escaped the IPC boundary.");
    string previewRevision=(string)Get(plugin,"NativeWardrobeRevision");
    Field(plugin,"appearanceStatus","Preparing appearance resources…");
    Check((string)Get(plugin,"NativeWardrobeRevision")==previewRevision,"Progress text invalidated an unchanged character preview.");
    Field(plugin,"appearanceStatus",null);
    var published=new Dictionary<string,string>{{"chara/test.mtrl","native-overlay.mtrl"}};
    var appearanceCollections=new HashSet<Guid>{a};Field(plugin,"appearanceCollections",appearanceCollections);
    Field(plugin,"appearancePublished",new Dictionary<Guid,Dictionary<string,string>>{{a,published}});
    state.Overrides[(a,"Aetherform appearance")]=new(published);
    var suspend=T("Plugin").GetMethod("WithoutNativeAppearance",flags)!.MakeGenericMethod(typeof(int));
    ResetCalls();bool sawClean=false;
    try{suspend.Invoke(plugin,[a,(Func<int>)(()=>{sawClean=!state.Overrides.ContainsKey((a,"Aetherform appearance"));throw new IOException("Simulated preview preparation failure");})]);}
    catch(TargetInvocationException ex)when(ex.InnerException is IOException){}
    Check(sawClean&&appearanceCollections.Contains(a)&&state.Overrides[(a,"Aetherform appearance")]["chara/test.mtrl"]=="native-overlay.mtrl","Failed preview did not restore suspended native resources.");
    Check(Count("redraw")==0&&(string)Call(plugin,"AppearanceGlobals")! == savedGlobals,"Preview preparation changed live scopes or redrew the real character while inputs were suspended.");
    int appearancePriority=(int)T("Plugin").GetField("AppearancePriority",flags)!.GetRawConstantValue()!;
    var layers=New("WardrobePreviewMap");
    Call(layers,"Add","chara/test.mtrl","wardrobe-body.mtrl",int.MaxValue-512,"wardrobe");
    Call(layers,"Add","chara/test.mdl","morphed-body.mdl",int.MaxValue-1024,"snapshot");
    Call(layers,"Add","chara/test.mtrl","native-overlay.mtrl",appearancePriority,"appearance");
    var winners=(IDictionary)Call(layers,"Resolve")!;
    Check((string)Get(winners["chara/test.mtrl"]!,"Path")=="native-overlay.mtrl"&&(string)Get(winners["chara/test.mdl"]!,"Path")=="morphed-body.mdl","Wardrobe body resources hide native overlays or discard the morphed model.");
    Check(appearancePriority+1>int.MaxValue-1024,"Self appearance loses to captured generated morph resources.");
    Field(plugin,"wardrobeSession","test-session");
    var capabilities=JsonNode.Parse((string)Call(plugin,"AppearanceCapabilities")!)!;
    var baselineRevision=capabilities["Revision"]!.GetValue<string>();
    var savedPreset=((IDictionary)Get(Get(profiles,"Presets"),"Items")).Values.Cast<object>().First();
    Prop(Get(savedPreset,"Nails"),"Finger1","#012345");
    var changedCapabilities=JsonNode.Parse((string)Call(plugin,"AppearanceCapabilities")!)!;
    Check(changedCapabilities["Session"]!.GetValue<string>()=="test-session"&&changedCapabilities["Revision"]!.GetValue<string>()!=baselineRevision,"AF preset changes are invisible to the live wardrobe refresh.");
    // A failed generation must be retried even when its requested revision stays identical.
    var miqote=Get(Get(profiles,"Presets"),"Miqote");
    foreach(string scope in new[]{"Tails","Ears"})Prop(miqote,scope,Enum.Parse(T("AppearanceScope"),"Off"));
    Prop(miqote,"TailCollections",new List<Guid>());Prop(miqote,"EarCollections",new List<Guid>());
    Field(plugin,"collections",new Dictionary<Guid,string>());
    Field(plugin,"appearanceCollections",new HashSet<Guid>());Field(plugin,"appearancePublished",new Dictionary<Guid,Dictionary<string,string>>());
    Field(plugin,"wardrobeCatalogueAt",long.MaxValue);Field(plugin,"wardrobeRevision","test");
    Field(plugin,"nextInputCheck",long.MaxValue);Field(plugin,"wardrobeNativeFiles",new Dictionary<string,string>());
    Field(plugin,"downloadLifetime",new CancellationTokenSource());
    Field(plugin,"log",DispatchProxy.Create(T("Plugin").GetField("log",flags)!.FieldType,typeof(SilentLog)));
    Field(plugin,"collections",new Dictionary<Guid,string>{{a,"Personal"}});
    Prop(miqote,"TailCollections",new List<Guid>{a});
    var jobs=(IDictionary)T("Plugin").GetField("appearanceJobs",flags)!.GetValue(plugin)!;
    void WaitForBuilds(){foreach(object build in jobs.Values)((Task)Get(build,"Task")).GetAwaiter().GetResult();}
    Call(plugin,"PollAppearance",root);WaitForBuilds();
    var initial=jobs[a]!;
    var resultType=Get(initial,"Task").GetType().GetGenericArguments()[0];
    var failedJob=typeof(Task).GetMethods().Single(m=>m.Name=="FromException"&&m.IsGenericMethod).MakeGenericMethod(resultType).Invoke(null,[new IOException("Transient appearance generation failure")])!;
    jobs[a]=New("Plugin+Build",Get(initial,"Key"),failedJob);
    Call(plugin,"PollAppearance",root);Call(plugin,"PollAppearance",root);
    Check(jobs[a]!=null&&!ReferenceEquals(Get(jobs[a]!,"Task"),failedJob),"Failed appearance generation remained stuck on the pending revision.");
    WaitForBuilds();
    Console.WriteLine("Identical-revision appearance generation retries after failure.");
    // Run actual publication with independent multi-collection targets and a live
    // wardrobe overlay. The fake deliberately has no temporary actor binding API.
    Guid unselected=Guid.NewGuid();
    Prop(miqote,"TailCollections",new List<Guid>{a,b});Prop(miqote,"EarCollections",new List<Guid>{b});
    Prop(catalogueManifest,"Tails",new Dictionary<string,string>{{"chara/test-tail.mdl","tail.mdl"}});
    Prop(catalogueManifest,"ReplacementEars",new Dictionary<string,string>{{"chara/test-ear.mdl","ear.mdl"}});
    Prop(catalogueManifest,"Hashes",new Dictionary<string,string>{{"tail.mdl","fixture"},{"ear.mdl","fixture"}});
    Field(catalogueAssets,"<Root>k__BackingField",root);
    Field(plugin,"collections",new Dictionary<Guid,string>{{a,"Personal"},{b,"Other collection"},{unselected,"Untargeted"}});
    jobs.Clear();Field(plugin,"wardrobeLivePresetSource",a);
    Field(plugin,"wardrobeNativeState",new Dictionary<string,string>{{"appearance:overlay-order","[]"}});
    Field(plugin,"wardrobeNativeFiles",new Dictionary<string,string>{{"chara/live-overlay.mtrl",Path.Combine(root,"overlay.mtrl")}});
    Field(plugin,"wardrobeNativeGlobals",Call(plugin,"LiveRevision",a));
    state.Mods[(a,"Proteus")]=new(true,10,[],false);
    ResetCalls();Call(plugin,"PollAppearance",root);WaitForBuilds();Call(plugin,"PollAppearance",root);
    Check(state.Overrides[(a,"Aetherform appearance")].ContainsKey("chara/test-tail.mdl")&&!state.Overrides[(a,"Aetherform appearance")].ContainsKey("chara/test-ear.mdl"),"Tail selection enabled ears in an unselected collection.");
    Check(state.Overrides[(b,"Aetherform appearance")].ContainsKey("chara/test-tail.mdl")&&state.Overrides[(b,"Aetherform appearance")].ContainsKey("chara/test-ear.mdl"),"Multiple selected collections lost tail/ear resources.");
    Check(!state.Overrides.ContainsKey((unselected,"Aetherform appearance")),"Appearance resources leaked into an unselected collection.");
    Check(state.Overrides[(a,"Aetherform appearance")].ContainsKey("chara/live-overlay.mtrl"),"Aetherloom overlays were not published to the persistent player collection.");
    state.Invoke("Penumbra.TrySetMod.V5",[a,"Proteus","",true]);
    int redrawCount=Count("redraw");for(int poll=0;poll<10;poll++)Call(plugin,"PollAppearance",root);
    Check(jobs.Count==0&&Count("redraw")==redrawCount,"Steady collection targets kept publishing or redrawing.");
    Check(state.Mods[(a,"Proteus")].Enabled,"The persistent player collection stopped accepting Proteus settings.");
    Console.WriteLine("Multiple collection publication, persistent Proteus-compatible player settings, live overlays, untargeted isolation and ten idle polls without redraws passed.");
    Prop(miqote,"TailCollections",new List<Guid>{a});
    ResetCalls();Call(plugin,"PollAppearance",root);
    Check(jobs.Count==1&&jobs.Contains(b),"One collection change rebuilt unrelated appearances.");
    WaitForBuilds();Call(plugin,"PollAppearance",root);
    Check(!state.Overrides[(b,"Aetherform appearance")].ContainsKey("chara/test-tail.mdl")&&Count("physics-add")==1,"Unchanged collection republished.");
    state.FailCollection=a;
    try{suspend.Invoke(plugin,[a,(Func<int>)(()=>0)]);throw new Exception("Restore failure was hidden");}
    catch(TargetInvocationException ex)when(ex.InnerException is InvalidOperationException){}
    Check(!state.Overrides.ContainsKey((a,"Aetherform appearance")),"Restore failure not injected");
    Call(plugin,"PollAppearance",root);
    Check(state.Overrides.ContainsKey((a,"Aetherform appearance"))&&jobs.Count==0,"Same-revision publication did not recover");
    // A collection without an assigned body must use a stable native job key.
    const string liveContext="Aetherloom.Live";
    string ApplyLive()=>(string)Call(plugin,"ApplyWardrobe",liveContext,0,
        """{"$race":"4","$gender":"1","$clan":"7","appearance:overlay-order":"[]"}""","{}")!;
    var contexts=(IDictionary)T("Plugin").GetField("wardrobeContexts",flags)!.GetValue(plugin)!;
    var natives=(IDictionary)T("Plugin").GetField("nativeJobs",flags)!.GetValue(plugin)!;
    string pendingReply=ApplyLive();
    Check(pendingReply.Contains("Preparing")&&contexts.Count==0&&natives.Count==1,"Live context was mutated during preparation: "+pendingReply);
    foreach(Task nativeJob in natives.Values)nativeJob.GetAwaiter().GetResult();
    string appliedReply=ApplyLive();
    Check(appliedReply==""&&contexts.Contains(liveContext),"Prepared live request did not complete: "+appliedReply);
    var cachedFiles=(Dictionary<string,string>)T("Plugin").GetField("wardrobeNativeFiles",flags)!.GetValue(plugin)!;
    Check(cachedFiles.ContainsKey("chara/test-tail.mdl"),"Missing native tail");
    Call(plugin,"ReleaseWardrobe",liveContext);
    Check(!contexts.Contains(liveContext)&&ApplyLive()==""&&natives.Count==1,"Identical live request missed the cache");
    Check(((Dictionary<string,string>)T("Plugin").GetField("wardrobeNativeFiles",flags)!.GetValue(plugin)!).ContainsKey("chara/test-tail.mdl"),"Release cleared the cached native result");
    Console.WriteLine("Live preparation, release and identical reapply without an assigned preset passed.");
    Field(plugin,"wardrobeNativeFiles",cachedFiles);Call(plugin,"ResetWardrobe");
    Check(cachedFiles.Count==1&&T("Plugin").GetField("wardrobeNativeState",flags)!.GetValue(plugin)==null,"Session reset mutated the cached result or retained live state.");
    Console.WriteLine("Selective appearance publication and wardrobe session invalidation passed.");
    string morphCache=Path.Combine(root,"morph-targets"),top=Path.Combine(root,"body-top.mdl"),bottom=Path.Combine(root,"body-bottom.mdl");
    File.WriteAllText(top,"identity-morph top fixture");File.WriteAllText(bottom,"identity-morph bottom fixture");
    var originalTargets=new Dictionary<string,string>{{"_top",top},{"_dwn",bottom}};
    var identityMorph=Activator.CreateInstance(T("AetherPreset").GetProperty("Customise")!.PropertyType)!;
    var morphStore=T("CustomiseMorphStore");
    var activeTargets=(Dictionary<string,string>)morphStore.GetMethod("Apply",flags)!.Invoke(null,[morphCache,originalTargets,identityMorph,null])!;
    string ResolveTarget(string game)=>game.EndsWith("c0201e0000_top.mdl")?activeTargets["_top"]:game.EndsWith("c0201e0000_dwn.mdl")?activeTargets["_dwn"]:game;
    bool originalAccepted=(bool)T("VanillaToAetherform").GetMethod("Supplies",flags)!.Invoke(null,["_top",(ushort)801,originalTargets,(Func<string,string>)ResolveTarget])!;
    Check(!originalAccepted,"Customise+ regression did not reproduce original-body gate rejection.");
    var refitGate=morphStore.GetMethod("RefitTargets",flags)!;
    var acceptedTargets=(Dictionary<string,string>?)refitGate.Invoke(null,[morphCache,originalTargets,identityMorph,(ushort)801,(Func<string,string>)ResolveTarget,null]);
    Check(acceptedTargets!=null&&acceptedTargets["_top"]==activeTargets["_top"]&&acceptedTargets["_dwn"]==activeTargets["_dwn"],"Active Customise+ body was rejected or refitting used a different body than display.");
    string OtherBody(string game)=>game.EndsWith("c0201e0000_top.mdl")?Path.Combine(root,"unrelated.mdl"):ResolveTarget(game);
    Check(refitGate.Invoke(null,[morphCache,originalTargets,identityMorph,(ushort)801,(Func<string,string>)OtherBody,null])==null,"Customise+ target detection accepted an unrelated body override.");
    // Reproduce the real publication boundary: private morphed bodies are copied
    // into the installed mod before Penumbra resolves them.
    string privateCache=Path.Combine(state.ConfigRoot,"geometry-morphs");
    var publisher=New("SyncedResources");
    Dictionary<string,string> Publish(IReadOnlyDictionary<string,string> files)=>(Dictionary<string,string>)Call(publisher,"Prepare",root,"AF",state.ConfigRoot,files)!;
    foreach(var selectedMorph in new object?[]{identityMorph,null})
    {
        var working=(Dictionary<string,string>)morphStore.GetMethod("Apply",flags)!.Invoke(null,[privateCache,originalTargets,selectedMorph,null])!;
        var publishedTargets=Publish(working);
        if(selectedMorph!=null)Check(publishedTargets["_top"]!=working["_top"]&&publishedTargets["_top"].StartsWith(Path.Combine(root,"AF")),"Sync regression fixture did not publish private morphed bodies into the installed mod.");
        foreach(ushort race in new ushort[]{201,801})
        {
            string ResolvePublished(string game)=>game.EndsWith("_top.mdl")?publishedTargets["_top"]:game.EndsWith("_dwn.mdl")?publishedTargets["_dwn"]:game;
            var accepted=(Dictionary<string,string>?)refitGate.Invoke(null,[privateCache,originalTargets,selectedMorph,race,(Func<string,string>)ResolvePublished,(Func<IReadOnlyDictionary<string,string>,Dictionary<string,string>>)Publish]);
            Check(accepted!=null&&accepted["_top"]==working["_top"]&&accepted["_dwn"]==working["_dwn"],"Published AF body was rejected or canonical solver shape identity changed.");
            foreach(string overridden in new[]{"c0201e0000_top.mdl",$"c{race:0000}e0000_dwn.mdl"})
            {
                string ResolveOverride(string game)=>game.EndsWith(overridden)?Path.Combine(root,"unrelated.mdl"):ResolvePublished(game);
                Check(refitGate.Invoke(null,[privateCache,originalTargets,selectedMorph,race,(Func<string,string>)ResolveOverride,(Func<IReadOnlyDictionary<string,string>,Dictionary<string,string>>)Publish])==null,"An unrelated shared/racial body override bypassed published target protection.");
            }
        }
    }
    Console.WriteLine("Published Customise+ and unmorphed body recognition, canonical refit shape identity and shared/racial unrelated-body protection passed.");
    Console.WriteLine("Native global IPC Apply/Discard, stale-write protection, independent scopes, overlay/body priorities and failed-preview source restoration passed.");
    ((IDisposable)bank).Dispose();
    Console.WriteLine("Page-free JSON configuration and actual Apply/Discard IPC wiring passed: shared presets, physics-only isolation, body reload/options, retired integration isolation, inheritance, rejected-write rollback and independent collection disable.");
}
finally{Directory.Delete(root,true);string privateRoot=Path.GetFullPath(root+"-private");if(!privateRoot.StartsWith(Path.GetFullPath(Path.GetTempPath())+"af-preset-wiring-",StringComparison.OrdinalIgnoreCase))throw new Exception("Unexpected private test directory");if(Directory.Exists(privateRoot))Directory.Delete(privateRoot,true);}

public class ApiProxy:DispatchProxy
{
    public FakePenumbra State=null!;
    protected override object? Invoke(MethodInfo? method,object?[]? args)
    {
        if(method!.Name=="GetIpcSubscriber"){var gate=DispatchProxy.Create(method.ReturnType,typeof(GateProxy));((GateProxy)gate).State=State;((GateProxy)gate).Label=(string)args![0]!;return gate;}
        if(method.Name=="GetPluginConfigDirectory")return State.ConfigRoot;
        throw new NotSupportedException(method.Name);
    }
}
public class GateProxy:DispatchProxy
{
    public FakePenumbra State=null!;public string Label="";
    protected override object? Invoke(MethodInfo? method,object?[]? args)=>method!.Name is "get_HasFunction" or "get_HasAction"?(Label!="Aetherloom.RefitLibrary.V1"||State.LoomLoaded):State.Invoke(Label,args??[]);
}
public class TestActor:DispatchProxy
{
    protected override object? Invoke(MethodInfo? method,object?[]? args)=>method!.Name=="get_ObjectIndex"?(ushort)0:throw new NotSupportedException(method.Name);
}
public class SilentLog:DispatchProxy
{
    protected override object? Invoke(MethodInfo? method,object?[]? args)=>null;
}
public class TestObjects:DispatchProxy
{
    public object Actor=null!;
    protected override object? Invoke(MethodInfo? method,object?[]? args)
    {
        if(method!.Name=="get_LocalPlayer")return null;
        if(method!.Name=="GetEnumerator")
        {
            var element=method.ReturnType.GetGenericArguments().FirstOrDefault();
            if(element==null)return Array.Empty<object>().GetEnumerator();
            var list=Activator.CreateInstance(typeof(List<>).MakeGenericType(element))!;list.GetType().GetMethod("Add")!.Invoke(list,[Actor]);return list.GetType().GetMethod("GetEnumerator")!.Invoke(list,null);
        }
        throw new NotSupportedException(method.Name);
    }
}
public sealed record Mod(bool Enabled,int Priority,Dictionary<string,List<string>> Options,bool Inherited)
{
    public Mod Copy()=>new(Enabled,Priority,Options.ToDictionary(p=>p.Key,p=>p.Value.ToList()),Inherited);
    public bool Same(Mod other)=>Enabled==other.Enabled&&Priority==other.Priority&&Inherited==other.Inherited&&Options.Count==other.Options.Count&&Options.All(p=>other.Options.TryGetValue(p.Key,out var values)&&values.SequenceEqual(p.Value));
}
public sealed class FakePenumbra(string root,Guid actorCollection,string metadata)
{
    public string[]? RefitOptions;
    public bool LoomLoaded;
    public string ConfigRoot=>root+"-private";
    public readonly Dictionary<(Guid,string),Mod> Mods=[];public readonly List<string> Calls=[];public readonly Dictionary<Guid,Dictionary<string,string>> Paths=[];public readonly Dictionary<(Guid,string),Dictionary<string,string>> Overrides=[];public Guid? FailCollection;public bool FailReload;public bool RejectRestore;public bool RequireDetachedReload;
    private void Merge(Guid id)
    {
        var merged=new Dictionary<string,string>();foreach(var pair in Overrides.Where(p=>p.Key.Item1==id))foreach(var file in pair.Value)merged[file.Key]=file.Value;
        if(merged.Count==0)Paths.Remove(id);else Paths[id]=merged;
    }
    public object? Invoke(string label,object?[] args)
    {
        if(label=="Penumbra.ResolvePaths")return (0,(string[])args[1]!,Array.Empty<string[]>());
        if(label=="Penumbra.RemoveAllTemporaryModSettings.V5")return 0;
        if(label=="Penumbra.GetModDirectory")return root;
        if(label=="Penumbra.GetAvailableModSettings.V5"&&RefitOptions!=null)
            return new Dictionary<string,(string[],int)>{{"Sizes",(RefitOptions,0)}};
        if(label=="Penumbra.GetAvailableModSettings.V5")return (IReadOnlyDictionary<string,(string[],int)>)JsonNode.Parse(File.ReadAllBytes(metadata))!["Groups"]!.AsArray().ToDictionary(g=>g!["Name"]!.GetValue<string>(),g=>(g!["Options"]!.AsArray().Select(o=>o!["Name"]!.GetValue<string>()).ToArray(),0));
        if(label=="Penumbra.GetCollections.V5")return Mods.Keys.Select(k=>k.Item1).Distinct().Append(Guid.Empty).ToDictionary(id=>id,id=>id.ToString());
        if(label=="Penumbra.GetCollectionForObject.V5")return (true,true,(actorCollection,"Default"));
        if(label=="Penumbra.GetAllModSettings")return (0,((Dictionary<string,(bool,int,Dictionary<string,List<string>>,bool,bool)>?)Mods.Where(p=>p.Key.Item1==(Guid)args[0]!).ToDictionary(p=>p.Key.Item2,p=>(p.Value.Enabled,p.Value.Priority,p.Value.Copy().Options,p.Value.Inherited,false))));
        if(label=="Penumbra.RedrawObject.V5"){Calls.Add("redraw");return null;}
        if(label=="Penumbra.GetCurrentModSettingsWithTemp")
        {
            var value=Mods[((Guid)args[0]!, (string)args[1]!)];
            return (0,((bool,int,Dictionary<string,List<string>>,bool,bool)?)(value.Enabled,value.Priority,value.Copy().Options,value.Inherited,false));
        }
        if(label=="Penumbra.ReloadMod.V5")
        {
            Calls.Add("reload");
            if(RefitOptions!=null)RefitOptions=["Small","No fit"];
            if(RequireDetachedReload&&Mods.Any(p=>p.Key.Item2==(string)args[0]!&&!p.Value.Inherited))throw new NullReferenceException("Penumbra validates stale saved group indices before resizing on reload.");
            if(FailReload){FailReload=false;throw new IOException("Synthetic reload rejection");}
            JsonNode.Parse(File.ReadAllBytes(metadata));return 0;
        }
        if(label=="Penumbra.AddTemporaryMod.V5")
        {
            if(((Dictionary<string,string>)args[2]!).Values.Any(path=>Path.IsPathFullyQualified(path)&&Path.GetFullPath(path).StartsWith(Path.GetFullPath(ConfigRoot)+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase)))throw new Exception("Published a private plugin-cache path that sync clients cannot index");
            Guid id=(Guid)args[1]!;if(FailCollection==id){FailCollection=null;return 5;}
            string tag=(string)args[0]!;Overrides[(id,tag)]=new((Dictionary<string,string>)args[2]!);Merge(id);Calls.Add(tag.Contains("body")?"body-add":"physics-add");return 0;
        }
        if(label=="Penumbra.RemoveTemporaryMod.V5"){Guid id=(Guid)args[1]!;string tag=(string)args[0]!;Overrides.Remove((id,tag));Merge(id);Calls.Add(tag.Contains("body")?"body-remove":"physics-remove");return 0;}
        var key=((Guid)args[0]!, (string)args[1]!);var state=Mods[key];
        if(label=="Penumbra.TrySetModSetting.V5"&&RefitOptions!=null)
        {
            var option=(string)args[4]!;
            if(!RefitOptions.Contains(option))return 5;
            var copy=state.Copy();copy.Options[(string)args[3]!]=[option];Mods[key]=copy;return 0;
        }
        if(label=="Penumbra.TrySetModSettings.V5")
        {
            if(FailCollection==key.Item1&&key.Item2=="AF"){FailCollection=null;return 5;}
            string group=(string)args[3]!;var options=((IReadOnlyList<string>)args[4]!).ToList();
            if(key.Item2=="AF")
            {
                var native=JsonNode.Parse(File.ReadAllBytes(metadata))!["Groups"]!.AsArray().Single(g=>g!["Name"]!.GetValue<string>()==group)!;
                if(options.Any(value=>!native["Options"]!.AsArray().Any(o=>o!["Name"]!.GetValue<string>()==value)))throw new Exception("UI sent unavailable body option: "+group);
            }
            var updated=state.Copy();updated.Options[group]=options;Mods[key]=updated with{Inherited=false};Calls.Add("option:"+key.Item2);return 0;
        }
        if(label=="Penumbra.TrySetMod.V5"){if(RejectRestore){RejectRestore=false;return 7;}Mods[key]=state with{Enabled=(bool)args[3]!,Inherited=false};Calls.Add("enable:"+key.Item2);return 0;}
        if(label=="Penumbra.TrySetModPriority.V5"){Mods[key]=state with{Priority=(int)args[3]!,Inherited=false};return 0;}
        if(label=="Penumbra.TryInheritMod.V5")
        {
            bool inherited=(bool)args[3]!;Mods[key]=state with{Inherited=inherited,Options=!inherited&&key.Item2=="AF"&&JsonNode.Parse(File.ReadAllBytes(metadata))!["Groups"]!.AsArray().Count==0?new():state.Options};return 0;
        }
        throw new NotSupportedException(label);
    }
}
