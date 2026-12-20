using Aetherform;
using Aetherform.Geometry;
using System.Text.Json.Nodes;

internal static class PreparedAppearanceChecks
{
    internal static void Run()
    {
        var root=Directory.CreateTempSubdirectory("af-options-").FullName;
        try
        {
            string FileOf(string name)
            {
                var path=Path.Combine(root,name);
                File.WriteAllText(path,name);
                return path;
            }
            var dir=Path.Combine(root,AppearanceBook.Folder(Guid.NewGuid()));
            var files=new Dictionary<string,string>{
                ["chara/body_top.mdl"]=FileOf("top.mdl"),
                ["chara/body_dwn.mdl"]=FileOf("legs.mdl"),
                ["chara/glove_glv.mdl"]=FileOf("hand.mdl"),
                ["chara/mt_test_yafinger.mtrl"]=FileOf("red.mtrl"),
                ["chara/mt_test_yatoe.mtrl"]=FileOf("red.mtrl"),
                ["chara/physics.phyb"]=FileOf("motion.phyb"),
                ["chara/alt.tex"]="chara/source.tex"
            };
            void Check(bool value){if(!value)throw new Exception("Prepared appearance contract failed.");}
            JsonArray Meta()=>JsonNode.Parse("[{\"Type\":\"Shp\"}]")!.AsArray();
            var tattoo=new AppearanceBook.Builder(Path.Combine(root,"pair"),default);
            const string torso="chara/human/c0201/obj/body/b0001/material/mt_test.mtrl";
            tattoo.Add("test",new(){[torso]=FileOf("plain.mtrl")},[],legacy:new(){[torso]=FileOf("marked.mtrl")});
            var pair=tattoo.Book;
            var plain=pair.Selection("test",false);
            var marked=pair.Selection("test",true);
            int skin=Array.IndexOf(AppearanceBook.Groups,"Skin");
            Check(plain.Where((v,i)=>v!=marked[i]).Count()==1&&plain[skin]!=marked[skin]);
            Check(pair.SkinFor(marked[skin],false)==plain[skin]&&pair.SkinFor(marked[skin],true)==marked[skin]);
            Check(pair.SkinFor("Off",true)=="Off"&&pair.Selection("test",false).SequenceEqual(plain));
            Check(pair.Redirects(root,"test")[torso]!=pair.Redirects(root,"test",true)[torso]);
            var skins=new AppearanceBook.Builder(Path.Combine(root,"saved-skins"),default);
            const string paint="chara/aetherform/baked/paint.tex", shader="shader/sm5/shpk/aetherform_skin.shpk";
            var bakedFiles=new Dictionary<string,string>(files){[torso]=FileOf("baked.mtrl"),[paint]=FileOf("paint.tex")};
            skins.Add("b1-first",bakedFiles,Meta());
            var options=skins.NewOptions;
            skins.Add("b1-repeat",bakedFiles,Meta());
            Check(options==skins.NewOptions);
            var savedSkin=skins.Book.Selection("b1-first",false);
            Check(savedSkin.SequenceEqual(skins.Book.Selection("b1-repeat",true)));
            Check(skins.Book.Options["Skin"].Single(o=>o.Name==savedSkin[skin]).Files.ContainsKey(paint));
            skins.Add("realtime",new(files){[torso]=FileOf("preview.mtrl"),[shader]=FileOf("preview.shpk")},Meta());
            var realtime=skins.Book.Selection("realtime",false);
            Check(AppearanceBook.Groups.Where((g,i)=>savedSkin[i]!=realtime[i]).SequenceEqual(new[]{"Skin","Shader"}));
            Check(!skins.Book.Redirects(root,"b1-first").ContainsKey(shader)&&!skins.Book.Redirects(root,"realtime").ContainsKey(paint));
            var build=new AppearanceBook.Builder(dir,default);
            build.Add("red",files,Meta());
            files["chara/mt_test_yafinger.mtrl"]=FileOf("black.mtrl");
            build.Add("black",files,Meta());
            var book=build.Book;
            Check(book.Options["Body"][1].Files.Count==2&&book.Options["Body"].Count==2);
            Check(book.Options["Hands"].Count==2&&book.Options["Fingernails"].Count==3&&book.Options["Toenails"].Count==2);
            Check(book.Plans["red"].Zip(book.Plans["black"]).Count(x=>x.First!=x.Second)==1);
            using(var preview=build.Stage(true))Check(!Directory.Exists(dir)&&preview.Files==6);
            int events=0;
            using(var first=build.Stage(false))first.Commit(add=>{Check(add);events++;});
            var manifest=JsonNode.Parse(File.ReadAllBytes(Path.Combine(dir,"meta.json")))!;
            if(manifest["FileVersion"]!.GetValue<int>()!=4||manifest["Groups"]!.AsArray().Count!=AppearanceBook.Groups.Length)
                throw new Exception("Expected a native v4 mod with all groups.");
            var groups=manifest["Groups"]!.AsArray().OfType<JsonObject>().ToArray();
            Check(groups.All(g=>g["Type"]!.GetValue<string>()=="Single"));
            var ids=groups.SelectMany(g=>g["Options"]!.AsArray().OfType<JsonObject>()).Select(o=>o["Id"]!.GetValue<Guid>()).ToArray();
            Check(ids.Distinct().Count()==ids.Length);
            var saved=AppearanceBook.Read(dir);
            Check(saved.Plans["red"].SequenceEqual(book.Plans["red"]));
            var selected=AppearanceBook.Groups.Zip(saved.Plans["red"]).ToDictionary(p=>p.First,p=>new List<string>{p.Second});
            // A real installation can optionally be used as a read-only fixture.
            var fixture=Environment.GetEnvironmentVariable("AF_MIGRATION_FIXTURE");
            var original=fixture??dir;
            var legacy=AppearanceBook.Read(original);
            var active=fixture==null?"red":legacy.Plans.Keys.First();
            var settings=AppearanceBook.Groups.Zip(legacy.Plans[active]).ToDictionary(p=>p.First,p=>new List<string>{p.Second});
            var target=Directory.CreateDirectory(Path.Combine(root,"Aetherform (2)")).FullName;
            var metaPath=Path.Combine(target,"meta.json");
            var identity=Guid.NewGuid();
            if(fixture==null)
                File.WriteAllText(metaPath,new JsonObject{["Identifier"]=identity,["Version"]="0.3.1",["Name"]="Aetherform",["AetherformManaged"]=1,["Groups"]=new JsonArray()}.ToJsonString());
            else
            {
                var installed=Environment.GetEnvironmentVariable("AF_BODY_FIXTURE")!;
                File.Copy(Path.Combine(installed,"meta.json"),metaPath);
                identity=Guid.Parse(JsonNode.Parse(File.ReadAllText(metaPath))!["Identifier"]!.GetValue<string>());
                BodySources.Snapshot(installed,Path.Combine(root,"private"),default);
            }
            var beforeMeta=File.ReadAllBytes(metaPath);
            var migration=new AppearanceBook.Builder(target,default,true);
            var owner=Guid.NewGuid();
            Check(migration.ImportLegacy(original,settings,owner)==active);
            using(var update=migration.Stage(false))
            {
                try{update.Commit(_=>{if(File.Exists(Path.Combine(target,"prepared-v1.json")))throw new IOException("reload");});}
                catch(IOException){}
                Check(beforeMeta.SequenceEqual(File.ReadAllBytes(metaPath)));
            }
            using(var update=migration.Stage(false))update.Commit(add=>Check(!add));
            var migrated=AppearanceBook.Read(target);
            var afterMeta=JsonNode.Parse(File.ReadAllBytes(metaPath))!;
            Check(afterMeta["Identifier"]!.GetValue<Guid>()==identity&&afterMeta["Name"]!.GetValue<string>()=="Aetherform");
            var baseChoice=afterMeta["Groups"]!.AsArray().OfType<JsonObject>().Single(g=>g["Name"]!.GetValue<string>()==AppearanceBook.BaseGroup);
            Check(afterMeta["DefaultData"]!["Files"]!.AsObject().Count==0);
            Check(baseChoice["Options"]![1]!["Files"]!.AsObject().Count==0);
            if(fixture!=null)Check(JsonNode.DeepEquals(JsonNode.Parse(beforeMeta)!["DefaultData"]!["Files"],baseChoice["Options"]![0]!["Files"]));
            var redirects=migrated.Redirects(target,active);
            var sourcePaths=legacy.Redirects(original,active);
            Check(redirects.Count==sourcePaths.Count&&redirects.Values.Where(Path.IsPathFullyQualified).All(File.Exists));
            var top=redirects.First(kv=>kv.Key.EndsWith("_top.mdl"));
            var verify=new AppearanceBook.ModelCheck();
            Check(verify.Matches(target,top.Value,sourcePaths[top.Key]));
            Check(!verify.Matches(target,top.Value,files["chara/body_dwn.mdl"]));
            Check(!verify.Matches(target,sourcePaths[top.Key],sourcePaths[top.Key]));
            using(var unchanged=new AppearanceBook.Builder(target,default,true).Stage(false))Check(unchanged.Stage==null);
            var sizes=JsonNode.Parse("""{"Groups":[{"Name":"Sizes","Options":[{"Name":"Existing"}]}]}""")!.AsObject();
            Check(RefitModLayout.EnsureEmptySize(sizes)&&!RefitModLayout.EnsureEmptySize(sizes));
            Check(sizes["Groups"]![0]!["Options"]![0]!["Name"]!.GetValue<string>()=="Existing");
            Console.WriteLine($"Unified migration verified {redirects.Count} redirects, rollback, identity, model validation and stable size indices.");
            Check(!saved.Changes("red",selected).Any());
            Check(saved.Changes("black",selected).Single().Group=="Fingernails");
            var previewFiles=saved.Redirects(dir,"red");
            Check(previewFiles.Count==files.Count&&previewFiles["chara/alt.tex"]=="chara/source.tex");
            Check(File.ReadAllText(previewFiles["chara/mt_test_yafinger.mtrl"])=="red.mtrl");
            Check(Directory.GetFiles(Path.Combine(dir,"files")).Length==6);
            var again=new AppearanceBook.Builder(dir,default);
            Check(again.Current("red")&&again.Current("black")&&!again.Current("other"));
            again.Add("black",files,Meta());
            using(var same=again.Stage(false))
            {
                Check(same.Options==0&&same.Files==0&&same.Stage==null);
                same.Commit(_=>events++);
            }
            Check(events==1);
            files["chara/physics.phyb"]=FileOf("soft.phyb");
            again.Add("soft",files,Meta());
            using(var publication=again.Stage(false))
            {
                Check(publication.Options==1&&publication.Files==1);
                try{publication.Commit(add=>{if(++events==2)throw new IOException("Simulated reload failure");});throw new Exception();}
                catch(IOException){}
            }
            Check(!AppearanceBook.Read(dir).Plans.ContainsKey("soft")&&events==3);
            using(var retry=again.Stage(false))retry.Commit(add=>Check(!add));
            Check(AppearanceBook.Read(dir).Plans["red"].SequenceEqual(saved.Plans["red"]));
            File.SetLastWriteTimeUtc(files["chara/physics.phyb"],DateTime.UtcNow.AddMinutes(-20));
            Check(!again.Current("soft")&&again.Current("red"));
            var invalid=new Dictionary<string,string>(files);invalid.Remove("chara/body_dwn.mdl");
            try{again.Add("half",invalid,Meta());throw new Exception("Accepted half a body");}
            catch(InvalidDataException){}
            using var stop=new CancellationTokenSource();
            stop.Cancel();
            try{new AppearanceBook.Builder(dir,stop.Token).Add("cancel",files,Meta());throw new Exception();}
            catch(OperationCanceledException){}
            Console.WriteLine("Prepared appearance checks passed.");
        }
        finally{Directory.Delete(root,true);}
    }
}
