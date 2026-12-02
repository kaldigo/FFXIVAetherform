using System.Text.Json.Nodes;
using Aetherform;

internal static class BodyConfigurationCheck
{
    private static void Check(bool value,string message){if(!value)throw new Exception(message);}
    private static JsonObject Meta()
    {
        JsonObject Group(string name,int page,string[] options,int defaults=0,string type="Single") => new()
        {
            ["Name"]=name,["Page"]=page,["Type"]=type,["DefaultSettings"]=defaults,
            ["Options"]=new JsonArray(options.Select(o=>(JsonNode)new JsonObject{["Name"]=o,["Files"]=new JsonObject{["game/"+name]=o+".mdl"}}).ToArray())
        };
        return new JsonObject{["Name"]="Aetherform",["DefaultData"]=new JsonObject{["Files"]=new JsonObject{["skin"]="native.mdl"}},
            ["Groups"]=new JsonArray(Group("Skin Materials",0,["Off","Matte","Pores"],2),Group("Yet Another Skeleton",0,["Animation/General Usage","Posing"]),
            Group("Chest - Smallclothes",1,["None","Yiggle - Small","Yiggle - Medium","Yiggle - Buff - Medium"],2),
            Group("Legs - Smallclothes",1,["Yiggle - Medium - A","Yiggle - Medium - B","Yiggle - Large - B"],1),
            Group("Leg Options",1,["Hip Dips","Soft Butt"],0,"Combining"),Group("Viera Pubes",2,["Shaven","Custom","Off"]))};
    }
    internal static void Run()
    {
        var metadata=Meta();var config=new BodyConfiguration(metadata);
        Check(config.Groups.Count(g=>g.Page==0)==5 && config.Groups.Single(g=>g.Page==1).Name=="Viera Pubes","Body pages were not merged correctly or hair was lost.");
        var prior=new Dictionary<string,List<string>>{{"Skin Materials",["Pores"]},{"Yet Another Skeleton",["Off"]},{"Chest - Smallclothes",["Medium"]},
            {"Legs - Smallclothes",["Medium - B"]},{"Leg Options",["Hip Dips","Soft Butt"]},{"Viera Pubes",["Custom"]}};
        var migrated=config.Migrate(prior);
        Check(migrated.Choices["Chest - Smallclothes"].Single()=="Yiggle - Medium" && migrated.Choices["Legs - Smallclothes"].Single()=="Yiggle - Medium - B","Legacy sizes/anatomy were not preserved.");
        Check(migrated.Choices["Yet Another Skeleton"].Single()=="Animation/General Usage","Skeleton Off did not migrate.");
        Check(migrated.Choices["Leg Options"].Count==2 && migrated.Choices["Viera Pubes"].Single()=="Custom","Multiple flags or hair coverage changed.");
        var missing=BodyConfiguration.Copy(prior);missing["Chest - Smallclothes"]=["Yiggle - Buff - Large"];missing["Leg Options"]=[];
        Check(config.Migrate(missing).Choices["Chest - Smallclothes"].Single()=="Yiggle - Buff - Medium","Closest migration lost Buff in favor of a size match.");
        Check(config.Migrate(missing).Choices["Leg Options"].Count==0,"Empty multi choice reverted to flags.");
        missing["Chest - Smallclothes"]=["None"];Check(config.Migrate(missing).Choices["Chest - Smallclothes"].Single()=="Yiggle - Medium","Removed None did not use the authored default.");
        var a=Guid.NewGuid();var b=Guid.NewGuid();var profiles=new Dictionary<Guid,Dictionary<string,List<string>>>{{a,migrated.Choices},{b,config.Migrate(new Dictionary<string,List<string>>()).Choices}};
        var names=new Dictionary<Guid,string>{{a,"Default"},{b,"Other"}};var summary=config.Summarize(metadata,profiles,names);
        var groups=summary["Groups"]!.AsArray().OfType<JsonObject>().ToArray();
        Check(groups.Length==config.Groups.Length*3,"Per-collection summaries missing.");
        Check(JsonNode.DeepEquals(summary["DefaultData"],metadata["DefaultData"]),"Notes changed body defaults/assets.");
        for(int i=0;i<config.Groups.Length;i++)
        {
            var normalized=groups[i].DeepClone().AsObject();var options=normalized["Options"]!.AsArray();
            foreach(var option in options.OfType<JsonObject>().Where(o=>o["Name"]?.GetValue<string>()==BodySelection.Game).ToArray())options.Remove(option);
            Check(JsonNode.DeepEquals(normalized,metadata["Groups"]![i]),"Notes changed native choice data.");
        }
        foreach(var note in groups.Skip(config.Groups.Length))
            Check(note["Type"]!.GetValue<string>()=="Single"&&note["Options"]!.AsArray().Count==1&&note["Options"]![0]?["Files"]==null,"Applied notes redirect assets or expose competing choices.");
        Check(JsonNode.DeepEquals(summary,config.Summarize(summary,profiles,names)),"Repeated notes duplicate or change records.");
        Check(new BodyConfiguration(summary).Groups.Length==config.Groups.Length,"Applied notes were imported as editable controls.");
        var copy=BodyConfiguration.Copy(migrated.Choices);copy["Leg Options"].Clear();Check(migrated.Choices["Leg Options"].Count==2,"Staged edit mutated saved settings.");
        string dir=Path.Combine(Path.GetTempPath(),"af-body-config-"+Guid.NewGuid().ToString("N"));Directory.CreateDirectory(dir);
        try
        {
            string path=Path.Combine(dir,"meta.json"),asset=Path.Combine(dir,"native.mdl");File.WriteAllText(path,metadata.ToJsonString());File.WriteAllText(asset,"unchanged body asset");byte[] old=File.ReadAllBytes(path);
            int recoveries=0;bool failed=false;
            try{BodyConfiguration.Commit(path,summary,()=>throw new IOException("Rejected collection selection"),()=>recoveries++);}catch(IOException){failed=true;}
            Check(failed&&recoveries==1&&File.ReadAllBytes(path).SequenceEqual(old),"Rejected apply did not restore original metadata.");
            BodyConfiguration.Commit(path,summary,()=>{},()=>throw new Exception("Unneeded rollback"));
            Check(File.ReadAllText(asset)=="unchanged body asset"&&Directory.GetFiles(dir).Length==2,"Applying settings rewrote body assets or left temporary files.");
        }
        finally{Directory.Delete(dir,true);}
        var baseline=BodySetup.Package;Check(BodySetup.AcceptRelease(baseline,baseline)==baseline,"Pinned body release rejected.");
        foreach(var bad in new[]{baseline with{Url="https://example.com/body.pmp"},baseline with{Version="0.0.1"},baseline with{Sha256="no"},baseline with{Size=-1}})
        {bool rejected=false;try{BodySetup.AcceptRelease(bad,baseline);}catch(InvalidDataException){rejected=true;}Check(rejected,"Invalid or downgraded release accepted.");}
        Console.WriteLine("Body pages, staging, migration, closest-size traits, collection summaries, metadata rollback and release validation passed.");
    }
}
