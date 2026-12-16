using System.IO.Compression;
using System.Text.Json.Nodes;
using Aetherform;

internal static class BodyUpdateCheck
{
    private static void Check(bool value, string message) { if (!value) throw new Exception(message); }
    private static JsonObject Metadata() => new()
    {
        ["Name"]="Aetherform", ["Version"]="0.3.1", ["Identifier"]="incoming",
        ["Groups"]=new JsonArray(new[]{"Chest", "Legs", "Hands", "Feet"}.SelectMany(part => new[]{"Smallclothes", "Emperor's"}.Select(slot => (JsonNode)new JsonObject
        {
            ["Name"]=part+" - "+slot, ["DefaultSettings"]=2,
            ["Options"]=new JsonArray(new JsonObject{["Name"]="None"},new JsonObject{["Name"]="Yiggle - Small"},new JsonObject{["Name"]="Yiggle - Medium"})
        })).ToArray())
    };
    internal static void Package(string source, string output)
    {
        Directory.CreateDirectory(output);
        string prepared=BodySetup.PrepareInstallPackage(source,output,CancellationToken.None);
        using var before=ZipFile.OpenRead(source); using var after=ZipFile.OpenRead(prepared);
        using var reader=new StreamReader(after.GetEntry("meta.json")!.Open());
        var meta=JsonNode.Parse(reader.ReadToEnd())!.AsObject();Check(BodySetup.RequiredSlots(meta),"Real package retains a None body selector.");
        Check(NailExtension.IsPresent(meta),"Fresh import is missing the nail extension.");
        var catalog=new BodyConfiguration(meta);
        Check(BodySelection.Options(catalog,"Hands").Length==4,"YAB nail shapes missing from the real body.");
        foreach(var group in meta["Groups"]!.AsArray().OfType<JsonObject>().Where(g=>g["Type"]?.GetValue<string>()=="Imc"))Check(group["Identifier"]!=null&&group["DefaultEntry"]!=null,"Native nail IMC data was lost.");
        Check(catalog.Groups.Where(g=>g.Page==1).All(g=>g.Name.Contains("Pubes",StringComparison.OrdinalIgnoreCase)||g.Name.Contains("nail Options",StringComparison.Ordinal)),"The actual body hair page was mixed with body setup.");
        var defaults=catalog.Migrate(new Dictionary<string,List<string>>());
        Check(catalog.Migrate(defaults.Choices).Changes.Length==0,"Real body defaults do not round-trip.");
        string materialRoot=Path.Combine(output,"nail-color-check");Directory.CreateDirectory(materialRoot);
        var required=meta["Groups"]!.AsArray().OfType<JsonObject>().Single(g=>g["Name"]?.GetValue<string>()=="Required Files")["Options"]![0]!["Files"]!.AsObject();
        foreach(var pair in required.Where(p=>p.Key.Contains("_yafinger.mtrl",StringComparison.Ordinal)||p.Key.Contains("_yatoe.mtrl",StringComparison.Ordinal)))
        {
            string relative=pair.Value!.GetValue<string>(),target=Path.Combine(materialRoot,relative);Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            using var sourceMaterial=before.GetEntry(relative)!.Open();using var dest=File.Create(target);sourceMaterial.CopyTo(dest);
        }
        var colorPreset=new AetherPreset();colorPreset.Nails.Finger1="#FF0000";colorPreset.Nails.Finger2="#00FF00";
        var colorFiles=NailMaterials.Files(materialRoot,meta,colorPreset);
        Check(colorFiles.Count>0,"The real material did not receive color variants.");
        Check(new BodyConfiguration(meta).Groups.All(g=>g.Name!=NailMaterials.GroupName),"Managed nail variants leaked into body controls.");
        var book=new PresetBook();var preset=book.Add("Defaults");preset.Body=catalog.Migrate(new Dictionary<string,List<string>>()).Choices;
        var clean=ManagedBody.Clean(meta);var flat=ManagedBody.Flatten(clean);
        Check(flat["Groups"]!.AsArray().Count==0&&flat["PageNames"]==null,"Real body still exposes configuration pages.");
        var withModifiers=BodyConfiguration.Copy(preset.Body);withModifiers["Leg Options"]=["Hip Dips","Soft Butt"];
        foreach(string name in withModifiers.Keys.Where(k=>k.Contains("nail Options")).ToArray())withModifiers[name]=["Painted Nails"];
        var baseline=ManagedBody.Resolve(clean,withModifiers);
        foreach(var group in clean["Groups"]!.AsArray().OfType<JsonObject>().Where(g=>g["Type"]?.GetValue<string>()=="Single"))
            foreach(var option in group["Options"]!.AsArray().OfType<JsonObject>())
            {
                var desired=BodyConfiguration.Copy(preset.Body);desired[group["Name"]!.GetValue<string>()]=[option["Name"]!.GetValue<string>()];var data=ManagedBody.Resolve(clean,desired).Data;
                foreach(var pair in flat["DefaultData"]!["Files"]!.AsObject())Check(data["Files"]![pair.Key]!=null||data["FileSwaps"]![pair.Key]!=null,"Fallback resources leak an optional body setting: "+group["Name"]);
            }
        File.WriteAllText(Path.Combine(output,"managed-manipulations.base64"),baseline.Manipulations());
        foreach(string part in new[]{"Chest","Legs","Hands","Feet"})
            foreach(string outfit in new[]{"Smallclothes","Emperor's"})
            {
                string name=part+" - "+outfit;var group=clean["Groups"]!.AsArray().OfType<JsonObject>().Single(g=>g["Name"]!.GetValue<string>()==name);
                foreach(var option in group["Options"]!.AsArray().OfType<JsonObject>().Where(o=>o["Name"]!.GetValue<string>()!=BodySelection.Game))
                {
                    var desired=BodyConfiguration.Copy(preset.Body);desired[name]=[option["Name"]!.GetValue<string>()];var resolved=ManagedBody.Resolve(clean,desired);
                    foreach(var pair in option["Files"]!.AsObject())Check(resolved.Data["Files"]![pair.Key]!.GetValue<string>()==pair.Value!.GetValue<string>(),"Resolved body file differs from the authored choice: "+name);
                }
            }
        var noReplacement=BodyConfiguration.Copy(preset.Body);noReplacement[BodySelection.Smallclothes]=["Off"];noReplacement[BodySelection.Emperors]=["Off"];
        Check(!ManagedBody.Resolve(clean,noReplacement).Data["Files"]!.AsObject().Any(p=>p.Key.Contains("/model/c0201e0000_")||p.Key.Contains("/model/c0201e0279_")),"Disabling replacements retained body model overrides.");
        string recordPath=Path.Combine(materialRoot,ManagedBody.FileName),metaPath=Path.Combine(materialRoot,"meta.json");
        ManagedBody.Write(recordPath,ManagedBody.Record(clean,book));ManagedBody.Write(metaPath,flat);var originalMeta=File.ReadAllBytes(metaPath);
        preset.Nails.Finger1="#FF0000";ManagedBody.Write(recordPath,ManagedBody.Record(clean,book));
        Check(File.ReadAllBytes(metaPath).SequenceEqual(originalMeta)&&ManagedBody.ReadCatalogue(materialRoot)["Groups"]!.AsArray().Count==clean["Groups"]!.AsArray().Count,"JSON-only settings update changed Penumbra metadata or lost the catalogue.");
        Console.WriteLine("Real body: all authored part choices resolve from JSON; replacement-off removes model redirects; JSON updates leave page-free metadata unchanged.");
        int count=0;
        foreach(var entry in before.Entries.Where(e=>e.FullName!="meta.json"))
        {
            using var original=entry.Open();using var updated=after.GetEntry(entry.FullName)!.Open();
            Check(System.Security.Cryptography.SHA256.HashData(original).SequenceEqual(System.Security.Cryptography.SHA256.HashData(updated)),"Option migration changed body assets: "+entry.FullName);count++;
        }
        Console.WriteLine($"Real body package: all eight required selectors verified; {count} assets preserved byte-for-byte. Prepared at {prepared}");
    }
    internal static void Run()
    {
        var metadata=Metadata(); Check(!BodySetup.RequiredSlots(metadata),"Old selectors were accepted.");
        BodySetup.RequireSlots(metadata); Check(BodySetup.RequiredSlots(metadata),"Required selectors were not recognized.");
        foreach(var group in metadata["Groups"]!.AsArray().OfType<JsonObject>())
            Check(group["Options"]![group["DefaultSettings"]!.GetValue<int>()]!["Name"]!.GetValue<string>()=="Yiggle - Medium","Removing None changed an existing default.");
        var noneDefault=Metadata();noneDefault["Groups"]![0]!["DefaultSettings"]=0;BodySetup.RequireSlots(noneDefault);
        Check(noneDefault["Groups"]![0]!["Options"]![noneDefault["Groups"]![0]!["DefaultSettings"]!.GetValue<int>()]!["Name"]!.GetValue<string>()!="None","Removed default was left invalid.");
        string root=Path.Combine(Path.GetTempPath(),"af-update-test-"+Guid.NewGuid().ToString("N"));Directory.CreateDirectory(root);
        try
        {
            string mods=Path.Combine(root,"mods"),folder=Path.Combine(mods,"My existing AF"),stage=Path.Combine(root,"staging"),package=Path.Combine(root,"body.pmp");
            Directory.CreateDirectory(folder);var old=Metadata();old["Identifier"]="installed";old["Version"]="0.3.0";
            File.WriteAllText(Path.Combine(folder,"meta.json"),old.ToJsonString());File.WriteAllText(Path.Combine(folder,"shared.mdl"),"old");File.WriteAllText(Path.Combine(folder,"user-file.txt"),"keep");
            void Package(bool unsafePath=false)
            {
                File.Delete(package);using var zip=ZipFile.Open(package,ZipArchiveMode.Create);
                using(var w=new StreamWriter(zip.CreateEntry("meta.json").Open()))w.Write(Metadata().ToJsonString());
                using(var w=new StreamWriter(zip.CreateEntry("shared.mdl").Open()))w.Write("new");
                using(var w=new StreamWriter(zip.CreateEntry(unsafePath?"../escape.txt":"new.mdl").Open()))w.Write("new asset");
            }
            Package();var original=File.ReadAllBytes(Path.Combine(folder,"meta.json"));
            using(var oldMetadata=new FileStream(Path.Combine(folder,"meta.json"),FileMode.Open,FileAccess.Read,FileShare.Read|FileShare.Delete))
            using(var oldModel=new FileStream(Path.Combine(folder,"shared.mdl"),FileMode.Open,FileAccess.Read,FileShare.Read|FileShare.Delete))
            using(var update=BodyModUpdate.Apply(package,mods,"My existing AF",stage,CancellationToken.None))
            {
                int calls=0;bool failed=false;try{update.Complete(()=>{if(++calls==1){File.WriteAllText(Path.Combine(folder,ManagedBody.FileName),"failed new configuration");throw new IOException("reload rejected");}});}catch(IOException){failed=true;}
                Check(failed&&calls==2&&!File.Exists(Path.Combine(folder,ManagedBody.FileName)),"Rejected reload did not restore metadata/configuration and reload the original body.");
            }
            Check(File.ReadAllBytes(Path.Combine(folder,"meta.json")).SequenceEqual(original)&&File.ReadAllText(Path.Combine(folder,"shared.mdl"))=="old"&&!File.Exists(Path.Combine(folder,"new.mdl")),"Rollback did not restore the installed mod.");
            File.WriteAllText(Path.Combine(folder,ManagedBody.FileName),"saved body configuration");
            using(var update=BodyModUpdate.Apply(package,mods,"My existing AF",stage,CancellationToken.None))
            {
                bool failed=false;try{update.Complete(()=>{File.WriteAllText(Path.Combine(folder,ManagedBody.FileName),"rejected replacement");throw new IOException("reload failed");},()=>{});}catch(IOException){failed=true;}
                Check(failed&&File.ReadAllText(Path.Combine(folder,ManagedBody.FileName))=="saved body configuration","Rejected asset update lost the existing mod-local JSON.");
            }
            Package(true);bool declined=false;try{using var update=BodyModUpdate.Apply(package,mods,"My existing AF",stage,CancellationToken.None);}catch(InvalidDataException){declined=true;}
            Check(declined&&!File.Exists(Path.Combine(mods,"escape.txt"))&&File.ReadAllText(Path.Combine(folder,"shared.mdl"))=="old","Unsafe archive changed installed files.");
            Package();using(var update=BodyModUpdate.Apply(package,mods,"My existing AF",stage,CancellationToken.None))update.Complete(()=>{});
            var installed=JsonNode.Parse(File.ReadAllBytes(Path.Combine(folder,"meta.json")))!.AsObject();
            Check(Directory.GetDirectories(mods).Length==1&&installed["Identifier"]!.GetValue<string>()=="installed"&&BodySetup.RequiredSlots(installed),"Update created another mod or lost identity/options.");
            Check(File.ReadAllText(Path.Combine(folder,"shared.mdl"))=="new"&&File.Exists(Path.Combine(folder,"new.mdl"))&&File.ReadAllText(Path.Combine(folder,"user-file.txt"))=="keep","Update lost package or user files.");
            installed["AetherformManaged"]=1;
            installed["AetherformPrepared"]=1;
            var managed=installed.ToJsonString();
            File.WriteAllText(Path.Combine(folder,"meta.json"),managed);
            var settings=Path.Combine(folder,ManagedBody.FileName);
            if(File.Exists(settings))File.Delete(settings);
            using(var repair=BodyModUpdate.Apply(package,mods,"My existing AF",stage,CancellationToken.None))
            {
                Check(repair.CatalogueOnly&&BodySetup.RequiredSlots(ManagedBody.ReadCatalogue(folder)),"Did not repair missing managed catalogue");
            }
            Check(!File.Exists(settings),"Failed repair did not roll back");
            using(var repair=BodyModUpdate.Apply(package,mods,"My existing AF",stage,CancellationToken.None))
                repair.Complete(()=>Check(BodySetup.RequiredSlots(ManagedBody.ReadCatalogue(folder)),"Restored catalogue missing body choices"));
            Check(File.ReadAllText(Path.Combine(folder,"meta.json"))==managed,"Repair disturbed the live prepared mod");
            string prepared=BodySetup.PrepareInstallPackage(package,root,CancellationToken.None);
            using var archive=ZipFile.OpenRead(prepared);using var read=new StreamReader(archive.GetEntry("meta.json")!.Open());
            Check(BodySetup.RequiredSlots(JsonNode.Parse(read.ReadToEnd())!.AsObject()),"Fresh installation still has None selectors.");
        }
        finally { Directory.Delete(root,true); }
        var queue=new RefitQueue();queue.Set([new("one","First"),new("two","Second")]);queue.Start("one");queue.Detail("Model 2 of 3");
        var snapshot=queue.Snapshot;Check(snapshot.Active?.Key=="one"&&snapshot.Waiting.Single().Key=="two"&&snapshot.Detail=="Model 2 of 3","Processing and waiting items are incorrect.");
        queue.Start("two");Check(snapshot.Waiting.Length==1&&queue.Snapshot.Waiting.Length==0,"UI snapshot mutated or queue did not advance.");queue.Clear();Check(queue.Snapshot.Active==null&&queue.Snapshot.Waiting.Length==0&&queue.Snapshot.Detail=="","Finished/cancelled queue left stale status.");
        Console.WriteLine("Required selectors, in-place identity/assets, reload rollback, archive paths, fresh import and queue lifecycle checks passed.");
    }
}
