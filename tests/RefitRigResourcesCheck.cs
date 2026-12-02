using Aetherform;

internal static class RefitRigResourcesCheck
{
    internal static void Run()
    {
        string folder=Path.Combine(Path.GetTempPath(),"af-rig-"+Guid.NewGuid().ToString("N"));Directory.CreateDirectory(folder);
        try
        {
            const string game="chara/xls/boneDeformer/human.pbd";string path=Path.Combine(folder,"yas.pbd");File.WriteAllBytes(path,[1,2,3]);
            var cache=new RefitRigResources();var first=cache.Capture(_=>path,[game]);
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
        finally{foreach(string file in Directory.GetFiles(folder))File.Delete(file);Directory.Delete(folder);}
    }
}
