using Aetherform;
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
