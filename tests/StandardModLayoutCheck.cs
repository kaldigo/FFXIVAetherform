using System.Text.Json;
using System.Text.Json.Nodes;
using System.Security.Cryptography;
using Aetherform.Geometry;
internal static class StandardModLayoutCheck
{
    private const string Game="chara/equipment/e0649/model/c0201e0649_dwn.mdl";
    private static int count;
    private static void Check(bool value,string message){if(!value)throw new Exception(message);count++;}
    private static void Declines(Action action,string message){try{action();}catch(Exception e) when(e is IOException or InvalidDataException){count++;return;}throw new Exception(message);}
    private static string Hash(string file)=>Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(file)));
    private static JsonObject Read(string folder)=>JsonNode.Parse(File.ReadAllBytes(Path.Combine(folder,"meta.json")))!.AsObject();
    internal static void Run(string[] args)
    {
        string root=Path.GetFullPath(args[0]);if(Directory.Exists(root))throw new IOException("Choose a fresh check output");Directory.CreateDirectory(root);
        Check(RefitModLayout.Size("Yiggle - Medium","Yiggle - Medium - B")=="Medium | Medium","Physics prefix or ABC leaked into size");
        Check(RefitModLayout.Size("Small","Large - C",["Soft Butt","Hip Dips"])=="Small | Large + Hip Dips + Soft Butt","Body-shape modifiers lost or unstable");
        Check(RefitModLayout.SizeFromPreset("Yiggle - Medium / Medium - A / Hip Dips / Soft Butt")=="Medium | Medium + Hip Dips + Soft Butt","Preset label differs from explicit size");
        Check(RefitModLayout.Size("Small","Medium - A")==RefitModLayout.Size("Small","Medium - C"),"ABC creates duplicate size labels");
        Check(RefitModLayout.Choice("[AL] [AL] Open")=="[AL] Open","AL choice prefix is not idempotent");
        Check(RefitModLayout.Choice("  [AL] Open  ")=="[AL] Open","Leading whitespace duplicates AL prefix");
        var bank=RefitModLayout.New("Shapes",Guid.NewGuid().ToString());
        const string digest="0123456789abcdef";
        string[] labels=["V4 female "+digest,"V4 standard "+digest,"V4 highlander "+digest,
            "V5 female "+digest,"V5 female | "+digest];
        Check(RefitModLayout.ShapePreset("female",digest,true)==labels[4],"V5 label must survive normalization by stable V4");
        Check(RefitModLayout.ShapePreset("standard",digest,false)==labels[1],"Existing male key changed");
        foreach(string label in labels)
        {
            Check(RefitModLayout.SizeFromPreset(label)==label,"Shape lookup changed the generated key");
            RefitModLayout.AddSize(bank,label,RefitModLayout.EmptyData(),label,"revision");
        }
        RefitModLayout.EnsureEmptySize(bank);
        RefitModLayout.NormalizeGenerated(bank);
        foreach(string label in labels)
        {
            Check(RefitModLayout.HasSize(bank,label,label,"revision"),"Shape normalization lost a saved fit");
            Check(!RefitModLayout.HasSize(bank,label,"other","revision"),"Reused another shape");
        }
        foreach(string invalid in new[]{"V4 hr3 "+digest,"V5 hr3 "+digest,"V5 standard "+digest,"V5 female abc",
            "V5 female "+digest+"x","V5 female | "+digest+"\n","V6 female "+digest,"Medium"})
            Declines(()=>RefitModLayout.SizeFromPreset(invalid),"Unsupported or incomplete preset accepted: "+invalid);
        var modifiers=RefitModLayout.New("Modifier combinations",Guid.NewGuid().ToString());
        foreach(var active in new string[][]{[],["Hip Dips"],["Soft Butt"],["Hip Dips","Soft Butt"]})
            RefitModLayout.AddSize(modifiers,RefitModLayout.Size("Medium","Medium - B",active),RefitModLayout.EmptyData(),"shape",string.Join('/',active));
        Check(RefitModLayout.SizeGroup(modifiers)["Options"]!.AsArray().Count==4,"Hip Dips and Soft Butt combinations collide");
        var meta=RefitModLayout.New("Test",Guid.NewGuid().ToString());
        var payload=RefitModLayout.EmptyData();payload["Files"]![Game]="one.mdl";
        RefitModLayout.AddSize(meta,"Small | Medium",payload,"shape-1","rev-1");
        RefitModLayout.AddSize(meta,"Large | Medium",payload,"shape-2","rev-1");
        RefitModLayout.AddSize(meta,"Small | Medium",payload,"shape-3","rev-2");
        Check(RefitModLayout.SizeGroup(meta)["Options"]!.AsArray().Count==2,"Updated size duplicated or removed other sizes");
        Check(RefitModLayout.HasSize(meta,"Small | Medium","shape-3","rev-2")&&!RefitModLayout.HasSize(meta,"Small | Medium","shape-1","rev-1"),"Stale revision accepted");
        Check(!RefitModLayout.HasSize(meta,"Small | Medium","shape-3","rev-2",root),"Missing file accepted as available");
        var control=JsonNode.Parse("""{"Name":"Trim","Type":"Single","DefaultSettings":0,"Options":[{"Name":"Show","Files":{}},{"Name":"Hide","Files":{}}]}""")!.AsObject();
        RefitModLayout.AddInstructionGroup(meta,control);RefitModLayout.AddInstructionGroup(meta,control);
        Check(meta["Groups"]!.AsArray().Count==2,"Instruction upsert duplicated a group");
        Check(meta["Groups"]![1]!["Name"]!.GetValue<string>()=="Trim"&&meta["Groups"]![1]!["Options"]![1]!["Name"]!.GetValue<string>()=="[AL] Hide","Prefix applied to group instead of choice");
        var texture=(JsonObject)control.DeepClone();texture["Name"]="Colour";texture["Options"]![1]!["Files"]!["chara/test/colour.tex"]="colour.tex";
        RefitModLayout.AddInstructionGroup(meta,texture);Check(meta["Groups"]!.AsArray().Count==3,"Size-independent texture option was rejected");
        var duplicate=(JsonObject)control.DeepClone();duplicate["Options"]![1]!["Name"]="[AL] Show";
        Declines(()=>RefitModLayout.AddInstructionGroup(meta,duplicate),"Normalized duplicate choices were accepted");
        var unsafeControl=(JsonObject)control.DeepClone();unsafeControl["Options"]![1]!["Files"]![Game]="small-only.mdl";
        Declines(()=>RefitModLayout.AddInstructionGroup(meta,unsafeControl),"Small-only custom mesh published for large size");
        string source=Path.Combine(root,"source");Directory.CreateDirectory(source);
        foreach(string file in new[]{"base.mdl","large.mdl","open.mdl","closed.mdl","low.tex","selected.tex"})File.WriteAllBytes(Path.Combine(source,file),System.Text.Encoding.UTF8.GetBytes(file));
        var original=JsonNode.Parse("""
        {"FileVersion":4,"Name":"Source outfit","Identifier":"6df3853d-e3b1-4556-b8b6-8ceee2f6b7fe","PageNames":{"0":"Source sizes","4":"Source tweaks"},
         "DefaultData":{"Files":{},"FileSwaps":{},"Manipulations":[{"Type":"Imc","Manipulation":{"PrimaryId":1,"Entry":{"AttributeMask":1}}}]},
         "Groups":[
          {"Name":"Breast Size","Type":"Single","Priority":10,"DefaultSettings":0,"Options":[{"Name":"Small","Files":{}},{"Name":"Large","Files":{}}]},
          {"Name":"Cut","Type":"Combining","Priority":20,"DefaultSettings":0,"Options":[{"Name":"Open"}],"Containers":[{"Files":{}},{"Files":{}}]},
          {"Name":"Fabric","Type":"Multi","Priority":30,"DefaultSettings":0,"Options":[{"Name":"Dye","Files":{},"FileSwaps":{"chara/test/override.tex":"chara/test/replacement.tex"},"Manipulations":[{"Type":"Imc","Manipulation":{"Entry":{"AttributeMask":3},"PrimaryId":1}}]}]},
          {"Name":"Visible parts","Type":"Imc","DefaultSettings":0,"Identifier":{"ObjectType":"Equipment","PrimaryId":649,"Variant":1,"EquipSlot":"Legs"},"AllVariants":true,"OnlyAttributes":true,"DefaultEntry":{"AttributeMask":1,"MaterialId":1},"Options":[{"Name":"Trim","AttributeMask":4}]}
         ]}
        """)!.AsObject();
        original["DefaultData"]!["Files"]![Game]="base.mdl";original["DefaultData"]!["Files"]!["chara/test/override.tex"]="low.tex";
        original["Groups"]![0]!["Options"]![0]!["Files"]![Game]="missing-inactive.mdl";original["Groups"]![0]!["Options"]![1]!["Files"]![Game]="large.mdl";
        original["Groups"]![1]!["Containers"]![0]!["Files"]![Game]="closed.mdl";original["Groups"]![1]!["Containers"]![1]!["Files"]![Game]="open.mdl";
        original["Groups"]![2]!["Options"]![0]!["Files"]!["chara/test/selected.tex"]="selected.tex";
        string manifest=Path.Combine(source,"meta.json");File.WriteAllText(manifest,original.ToJsonString());string sourceHash=Hash(manifest);
        var selected=new Dictionary<string,List<string>>{{"Breast Size",["Large"]},{"Cut",["Open"]},{"Fabric",["Dye"]},{"Visible parts",["Trim"]}};
        var frozen=RefitModLayout.SelectedSource(source,original,selected);
        Check(frozen["Files"]![Game]!.GetValue<string>()==Path.Combine(source,"open.mdl"),"Combining/model precedence differs from selected appearance");
        Check(!frozen["Files"]!.AsObject().ContainsKey("chara/test/override.tex")&&frozen["FileSwaps"]!["chara/test/override.tex"]!.GetValue<string>()=="chara/test/replacement.tex","Selected swap lost to lower-priority file");
        Check(frozen["Manipulations"]!.AsArray().Count==1&&frozen["Manipulations"]![0]!["Manipulation"]!["Entry"]!["AttributeMask"]!.GetValue<int>()==3,"Selected manipulation precedence or identity canonicalization failed");
        var imc=RefitModLayout.FrozenImc(original,selected).Single();
        Check(imc["DefaultEntry"]!["AttributeMask"]!.GetValue<uint>()==5&&imc["Options"]!.AsArray().Count==0&&imc["OnlyAttributes"]!.GetValue<bool>(),"Static selected IMC behavior was not preserved");
        string revision=StandaloneRefit.Revision(source),destination=Path.Combine(root,StandaloneRefit.DirectoryName(source,"first",revision));int calls=0;
        byte[] Convert(StandaloneRefit.Model model){calls++;Check(Path.GetFileName(model.File)=="open.mdl"&&model.Settings["Cut"].SequenceEqual(new[]{"Open"}),"Inactive model/context converted");return [9,8,7];}
        StandaloneRefit.Build(source,destination,"first",revision,selected,Convert,size:"Small | Medium");
        var saved=Read(destination);Check(calls==1,"All source variants were still being refitted");
        Check(saved["PageNames"]!["0"]!.GetValue<string>()=="Sizes"&&saved["PageNames"]!["1"]!.GetValue<string>()=="Options"&&saved["PageNames"]!.AsObject().Count==2,"Wrong tabs");
        Check(saved["Groups"]!.AsArray().OfType<JsonObject>().All(g=>g["Name"]!.GetValue<string>() is not ("Breast Size" or "Cut" or "Fabric" or "Visible parts")),"Source settings copied into output UI");
        Check(RefitModLayout.SourceSettings(saved)["Cut"].SequenceEqual(new[]{"Open"}),"Source provenance lost");
        string firstFile=RefitModLayout.SizeGroup(saved)["Options"]![0]!["Files"]![Game]!.GetValue<string>();
        Check(File.ReadAllBytes(Path.Combine(destination,firstFile)).SequenceEqual(new byte[]{9,8,7}),"Converted model not portable");
        Check(destination==Path.Combine(root,StandaloneRefit.DirectoryName(source,"second","other")),"Sizes still make separate mod directories");
        StandaloneRefit.Build(source,destination,"second",revision,selected,Convert,size:"Large | Medium + Hip Dips");
        saved=Read(destination);Check(RefitModLayout.SizeGroup(saved)["Options"]!.AsArray().Count==2,"Second size did not append to same dropdown");
        StandaloneRefit.Build(source,destination,"second",revision,selected,_=>throw new Exception("Idempotent output regenerated"),size:"Large | Medium + Hip Dips");count++;
        Check(Hash(manifest)==sourceHash,"Source manifest changed");
        var changedSelection=selected.ToDictionary(p=>p.Key,p=>p.Value.ToList());changedSelection["Cut"]=[];
        Declines(()=>StandaloneRefit.Build(source,destination,"second",revision,changedSelection,Convert,size:"Large | Medium + Hip Dips"),"A different source selection silently reused an old fit");
        string before=Hash(Path.Combine(destination,"meta.json"));
        Declines(()=>StandaloneRefit.Build(source,destination,"bad",revision,selected,_=>throw new InvalidDataException("test rejection"),size:"Medium | Large"),"Failed conversion not reported");
        Check(Hash(Path.Combine(destination,"meta.json"))==before&&!Directory.EnumerateDirectories(root,"*.building-*").Any(),"Failed update changed existing sizes or left a partial output");
        File.WriteAllBytes(Path.Combine(destination,firstFile),[6,6,6]);
        Declines(()=>StandaloneRefit.Build(source,destination,"updated",revision,selected,Convert,size:"Small | Medium"),"Manual model was replaced");
        Check(File.ReadAllBytes(Path.Combine(destination,firstFile)).SequenceEqual(new byte[]{6,6,6}),"Edited model changed");
        using(var stop=new CancellationTokenSource())
        {
            stop.Cancel();try{StandaloneRefit.Build(source,Path.Combine(root,"cancelled"),"cancel",revision,selected,Convert,stop.Token,size:"Small | Large");throw new Exception("Cancellation ignored");}catch(OperationCanceledException){count++;}
        }
        var legacy=JsonNode.Parse("""{"Groups":[{"Name":"Fit","Type":"Single","DefaultSettings":1,"Options":[{"Name":"Original","Files":{}},{"Name":"Yiggle - Medium + Yiggle - Medium - B + Hip Dips + Soft Butt [abc] Motion Fit 5 123","Files":{}}]}]}""")!.AsObject();
        RefitModLayout.NormalizeGenerated(legacy);Check(RefitModLayout.SizeGroup(legacy)["Options"]![0]!["Name"]!.GetValue<string>()=="Medium | Medium + Hip Dips + Soft Butt","Legacy size/shape migration wrong");
        if(args.Length==3)NativeExample(root,args[1],args[2]);
        else
        {
            RefitModLayout.EnsureEmptySize(legacy);
            RefitModLayout.NormalizeGenerated(legacy);
            RefitModLayout.AddSize(legacy,"V4 female 0123456789abcdef",RefitModLayout.EmptyData(),"second","revision");
            RefitModLayout.NormalizeGenerated(legacy);
            var entries=RefitModLayout.SizeGroup(legacy)["Options"]!.AsArray();
            Check(entries.Count==3&&entries[1]!["Name"]!.GetValue<string>()==RefitModLayout.NoFit,"No fit lost its position on republish");
        }
        File.WriteAllText(Path.Combine(root,"report.json"),JsonSerializer.Serialize(new{status="passed",checks=count,sourceUnchanged=true,standardSourceMod=destination,nativeExample=args.Length==3?Path.Combine(root,"native-example"):null},new JsonSerializerOptions{WriteIndented=true}));
        Console.WriteLine($"Standard mod publication: {count} checks passed.");
    }
    private static void NativeExample(string root,string model,string source)
    {
        string mixed=Directory.CreateDirectory(Path.Combine(root,"native-shapes")).FullName;
        RefitModLayout.Write(mixed,RefitModLayout.New("Shared shapes",Guid.NewGuid().ToString()));
        foreach(string key in new[]{"V4 female 0123456789abcdef","V5 female | 0123456789abcdef","V4 female 0000000000000000"})
        {
            var size=RefitModLayout.SizeFromPreset(key);
            Check(RefitModLayout.SaveVanilla(mixed,Game,Game,"_dwn","Aetherform",size,key,[],model,key,"version"),"Failed to publish "+key);
            Check(!RefitModLayout.SaveVanilla(mixed,Game,Game,"_dwn","Aetherform",size,key,[],model,key,"version"),"Republished "+key);
        }
        Check(RefitModLayout.HasSize(Read(mixed),"V5 female | 0123456789abcdef","V5 female | 0123456789abcdef","version",mixed),"Lost V5 size after another V4 write");
        string folder=Path.Combine(root,"native-example");Directory.CreateDirectory(folder);
        var meta=RefitModLayout.New("No.2 Type B Leggings — Aetherform",Guid.NewGuid().ToString());
        RefitStorage.Stamp(meta,RefitStorage.Manual,"vanilla");meta["AetherformLayoutTestProvenance"]="retained";RefitModLayout.Write(folder,meta);
        string preset="Yiggle - Medium / Yiggle - Medium - B / Hip Dips / Soft Butt",label=RefitModLayout.SizeFromPreset(preset);
        var targets=new Dictionary<string,string>();
        RefitModLayout.SaveVanilla(folder,Game,Game,"_dwn","Aetherform",label,preset,targets,model,"preview-shape","preview-revision");
        meta=Read(folder);var option=RefitModLayout.SizeGroup(meta)["Options"]!.AsArray().OfType<JsonObject>().Single();
        Check(meta["AetherformFitKind"]?.GetValue<string>()==RefitStorage.Manual&&meta["AetherformSourceBody"]?.GetValue<string>()=="Vanilla"&&meta["AetherformLayoutTestProvenance"]?.GetValue<string>()=="retained","Studio publication dropped top-level refit classification or provenance");
        Check(option["Name"]!.GetValue<string>()==label&&RefitModLayout.SizeGroup(meta)["Options"]!.AsArray().Count==1,"Native example has Original/debug entries");
        Check(Hash(Path.Combine(folder,option["Files"]![Game]!.GetValue<string>()))==Hash(model),"Publication changed native model bytes");
        RefitModLayout.SaveCustom(folder,Game,[new("example","Original fit",model)]);
        meta=Read(folder);Check(meta["Groups"]![1]!["Page"]!.GetValue<int>()==1&&meta["Groups"]![1]!["Options"]!.AsArray().All(o=>o!["Name"]!.GetValue<string>().StartsWith("[AL] ")),"Native custom options lost page or prefix");
        Check(!RefitModLayout.SaveVanilla(folder,Game,Game,"_dwn","Aetherform",label,preset,targets,model,"preview-shape","preview-revision"),"Native publication is not idempotent");
        var parked=Read(folder);
        RefitModLayout.EnsureEmptySize(parked);
        RefitModLayout.Write(folder,parked);
        RefitModLayout.SaveVanilla(folder,Game,Game,"_dwn","Aetherform",label,preset,targets,model,"preview-shape","preview-revision");
        Check(RefitModLayout.SizeGroup(Read(folder))["Options"]!.AsArray().Count==2,"No fit counted as a second mesh size");
        Check(File.Exists(source),"Original source was removed by publication");
        string fixture=Path.Combine(root,"native-size-storage-fixture");Directory.CreateDirectory(fixture);
        RefitModLayout.Write(fixture,RefitModLayout.New("Synthetic native size-storage test",Guid.NewGuid().ToString()));
        RefitModLayout.SaveVanilla(fixture,Game,Game,"_dwn","Aetherform","Small | Medium","Small / Medium - B",targets,model,"small-shape","small-revision");
        var firstSize=Read(fixture);
        RefitModLayout.EnsureEmptySize(firstSize);
        RefitModLayout.Write(fixture,firstSize);
        RefitModLayout.SaveVanilla(fixture,Game,Game,"_dwn","Aetherform","Large | Medium","Large / Medium - B",targets,model,"large-shape","large-revision");
        var both=Read(fixture);
        var names=RefitModLayout.SizeGroup(both)["Options"]!.AsArray().Select(o=>o!["Name"]!.GetValue<string>());
        Check(names.SequenceEqual(new[]{"Small | Medium",RefitModLayout.NoFit,"Large | Medium"}),"Saving a second size moved or dropped the empty option");
        Check(RefitModLayout.HasSize(both,"Small | Medium","small-shape","small-revision",fixture)&&RefitModLayout.HasSize(both,"Large | Medium","large-shape","large-revision",fixture),"Saving a second size dropped the first size's cache provenance");
        Check(RefitModLayout.SizeGroup(both)["DefaultSettings"]!.GetValue<int>()==2,"Published default is not the newly fitted size");
        RefitModLayout.SaveVanilla(fixture,Game,Game,"_dwn","Aetherform","Small | Medium","Small / Medium - B",targets,model,"small-shape","small-revision-2");
        Check(RefitModLayout.HasSize(Read(fixture),"Large | Medium","large-shape","large-revision",fixture),"Refreshing one size invalidated a different size");
        string edited=RefitModLayout.SizeGroup(Read(fixture))["Options"]![0]!["Files"]![Game]!.GetValue<string>();File.AppendAllText(Path.Combine(fixture,edited),"edited");string before=Hash(Path.Combine(fixture,"meta.json"));
        Declines(()=>RefitModLayout.SaveVanilla(fixture,Game,Game,"_dwn","Aetherform","Small | Medium","Small / Medium - B",targets,model,"small-shape","small-revision-3"),"Edited vanilla fit was overwritten");
        Check(Hash(Path.Combine(fixture,"meta.json"))==before,"Declined manual-edit update changed publication metadata");
    }
}
