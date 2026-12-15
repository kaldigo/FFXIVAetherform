using Aetherform;
using System.Text.Json;

internal static class PluginWorkCheck
{
    private static void Check(bool ok,string message){if(!ok)throw new Exception(message);}
    internal static void Run()
    {
        var a=Guid.NewGuid();var b=Guid.NewGuid();
        bool Read(Guid id,string mod,string name,bool ignoreInheritance,bool ignoreTemporary,int key)
        {
            Check(id==a&&mod=="AF"&&!ignoreInheritance&&key==0,"Invalid mod snapshot request");
            return ignoreTemporary;
        }
        Check(ModSettings.Read(a,"AF",true,Read)&&!ModSettings.Read(a,"AF",false,Read),"Temporary settings leaked into persistent snapshot");
        var root=Path.GetFullPath("af-test-config");
        var catalogue=Path.Combine(root,"appearance","assets","example");
        var roots=SyncResources.Roots(root,catalogue);
        Check(roots.Length==7&&roots[0]==catalogue&&roots.All(path=>path.StartsWith(root+Path.DirectorySeparatorChar)),
            "Unexpected sync resource scope");
        Check(!SyncResources.Roots(root,null).Contains(catalogue),"Unloaded catalogue exposed");
        var sync=new SyncRevision();
        var initial=sync.Read(a,false);
        Check(initial>0&&sync.Read(a,true)<0,"Busy publication exposed to sync");
        sync.Redrawn();sync.Tick();
        Check(sync.Read(a,false)<0,"Premature capture after redraw");
        sync.Tick();
        var ready=sync.Read(a,false);
        Check(ready>initial&&ready==sync.Read(a,false)&&sync.Read(b,false)>ready,"Capture revision stability");
        var queue=new RedrawQueue();
        queue.Collections([b],10);
        Check(!queue.PendingForPlayer(a)&&queue.PendingForPlayer(b),"Unrelated collection blocked player capture");
        queue.Clear();
        queue.Player(100);queue.Collections([a,b],100);
        var calls=new List<int>();
        Guid? Collection(int i)=>i==2?b:a;
        Check(!queue.Due(349)&&queue.Due(350),"Redraw debounce");
        queue.Flush([0,1,2],Collection,id=>id!=a,calls.Add);
        Check(calls.SequenceEqual([2]),"Unrelated actors stalled or unready actors redrawn");
        Check(queue.Due(10000),"Lost pending request");
        queue.Flush([0,1,2],Collection,id=>id!=a,calls.Add);
        Check(calls.Count==1,"Deadline forced a premature redraw");
        bool failed=false;
        try{queue.Flush([0,1,2],Collection,_=>true,i=>{if(i==1)throw new IOException();calls.Add(i);});}
        catch(IOException){failed=true;}
        queue.Flush([0,1,2],Collection,_=>true,calls.Add);
        Check(failed&&calls.SequenceEqual([2,0,1])&&!queue.Due(11000),"Redraw retry lost a request or repeated successes");
        Check(!queue.PendingForPlayer(a),"Completed redraw still blocking sync");
        var access=new ServiceAccess();
        Check(access.Read(()=>true),"Service unavailable before unload");
        access.Close();
        bool touched=false;
        try{access.Read(()=>touched=true);}catch(OperationCanceledException){}
        Check(!touched,"A worker entered a disposed service");
        var work=new PluginWork();
        var first=new TaskCompletionSource<int>();var second=new TaskCompletionSource<int>();
        work.Track(first.Task);work.Track(second.Task);
        var drain=work.Drain();
        second.SetResult(2);
        Check(!drain.IsCompleted,"Superseded work abandoned");
        first.SetCanceled();
        try{drain.GetAwaiter().GetResult();}catch(OperationCanceledException){}
        Check(work.Count==0,"Completed workers retained");
        string path=Path.GetTempFileName();
        try
        {
            var watch=new InputFiles();watch.Observe(path);
            var paths=new Dictionary<string,string>{{"test",path}};
            var before=InputFiles.Signature(paths,default);
            File.WriteAllText(path,"changed");
            Check(watch.Changed(default)&&!watch.Changed(default)&&InputFiles.Signature(paths,default)!=before,"In-place replacement not detected");
        }
        finally{File.Delete(path);}
        var saved=new PresetBook();
        for(int i=0;i<20;i++)
        {
            var preset=saved.Add("preset "+i);preset.Body["a"]=["x"];preset.Body["b"]=["y"];
            preset.Overlays["ink"]=new(){CustomColors=["red"]};
        }
        var draft=JsonSerializer.Deserialize<PresetBook>(JsonSerializer.Serialize(saved))!;
        var item=draft.Items.Values.First();
        item.Body=new(){{"b",["y"]},{"a",["x"]}};
        Check(PresetPlan.Changes(saved,draft)==0,"Dictionary order marked an unchanged preset dirty");
        long allocated=GC.GetAllocatedBytesForCurrentThread();
        for(int i=0;i<1000;i++)Check(PresetPlan.Changes(saved,draft)==0,"Idle comparison changed state");
        long delta=GC.GetAllocatedBytesForCurrentThread()-allocated;
        Check(delta<10000,"Idle preset comparison allocated "+delta+" bytes");
        item.Overlays["ink"].CustomColors[0]="blue";
        Check(PresetPlan.Changes(saved,draft)==1,"Nested colour edit went undetected");
        Console.WriteLine($"Worker ownership, snapshot flags, redraw retry, input invalidation and preset comparisons passed. 1000 idle comparisons of 20 presets allocated {delta} bytes.");
    }
}
