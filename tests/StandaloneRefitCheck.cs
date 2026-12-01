using Aetherform.Geometry;
internal static class StandaloneRefitCheck
{
    internal static void Run()
    {
        bool source=true,output=false;
        StandaloneRefit.Activate(()=>{},v=>output=v,false,[(Action<bool>)(v=>source=v)]);
        if(source||!output)throw new Exception("Standalone activation order failed");
        source=true;output=false;
        try{StandaloneRefit.Activate(()=>throw new IOException("test"),v=>output=v,false,[(Action<bool>)(v=>source=v)]);}catch(IOException){}
        if(!source||output)throw new Exception("Standalone activation rollback failed");
        StandardModLayoutCheck.Run([Path.Combine(Path.GetTempPath(),"af-standard-mod-"+Guid.NewGuid().ToString("N"))]);
    }
}
