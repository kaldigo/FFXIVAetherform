using Aetherform;

internal static class RefitRigResourcesCheck
{
    internal static void Run()
    {
        var parents=new Dictionary<string,string?> { ["iv_c_mune_r"]="wearer_override" };
        var resolver=typeof(Aetherform.Geometry.BodyGeometryMorph).GetMethod("SupplyMissingParents",
            System.Reflection.BindingFlags.Static|System.Reflection.BindingFlags.NonPublic)!;
        resolver.Invoke(null,[parents]);
        if(parents["iv_c_mune_l"]!="j_mune_l"||parents["iv_c_mune_r"]!="wearer_override")
            throw new Exception("Race export must inherit missing AF parents and preserve wearer parents");
        string folder=Path.Combine(Path.GetTempPath(),"af-rig-"+Guid.NewGuid().ToString("N"));Directory.CreateDirectory(folder);
        try
        {
            const string game="chara/xls/boneDeformer/human.pbd";string path=Path.Combine(folder,"yas.pbd");File.WriteAllBytes(path,[1,2,3]);
            var cache=new RefitRigResources();var first=cache.Capture(_=>path,[game]);
            string moved=Path.Combine(folder,"other");
            Directory.CreateDirectory(moved);
            string relocated=Path.Combine(moved,"new-name.pbd");
            File.Copy(path,relocated);
            if(cache.Capture(_=>relocated,[game]).Revision!=first.Revision)throw new Exception("Rig relocation invalidated a fit");
            foreach(string part in new[]{"_top.mdl","_dwn.mdl"})
            {
                File.Copy(path,Path.Combine(folder,part));
                File.Copy(path,Path.Combine(moved,part));
            }
            var body=Aetherform.Geometry.RefitContent.Body(folder);
            if(body!=Aetherform.Geometry.RefitContent.Body(moved))throw new Exception("Body location affected size");
            File.WriteAllBytes(Path.Combine(moved,"_dwn.mdl"),[3,4,5,6]);
            if(body==Aetherform.Geometry.RefitContent.Body(moved))throw new Exception("Leg change failed to invalidate the fit");
            byte[] ReadGame(string _)=>throw new Exception("Resolved YAS resource fell back to the game file");
            if(!first.Read(game,ReadGame).SequenceEqual(new byte[]{1,2,3}))throw new Exception("Wrong collection rig bytes");
            var copy=first.Read(game,ReadGame);copy[0]=99;
            if(first.Read(game,ReadGame)[0]!=1)throw new Exception("Worker mutated the captured rig");
            File.WriteAllBytes(path,[4,5,6,7]);var next=cache.Capture(_=>path,[game]);
            if(first.Revision==next.Revision||first.Read(game,ReadGame)[0]!=1||next.Read(game,ReadGame)[0]!=4)throw new Exception("Rig update did not invalidate the cache or changed an existing snapshot");
            var vanilla=cache.Capture(p=>p,[game]);if(vanilla.Read(game,_=>[8])[0]!=8)throw new Exception("Unmodified rig did not read its game resource");
            bool missing=false;try{cache.Capture(_=>Path.Combine(folder,"missing.pbd"),[game]);}catch(FileNotFoundException){missing=true;}
            if(!missing)throw new Exception("Missing resolved rig silently used vanilla");
            Console.WriteLine("Collection-resolved rig bytes, cache invalidation, worker isolation and explicit missing-resource failure passed.");
        }
        finally{Directory.Delete(folder,true);}
    }
}
