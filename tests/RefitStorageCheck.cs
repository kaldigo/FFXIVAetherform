using System.Text.Json.Nodes;
using System.Security.Cryptography;
using Aetherform.Geometry;

internal static class RefitStorageCheck
{
    internal static void Run()
    {
        void Check(bool value,string error){if(!value)throw new Exception(error);}
        Check(RefitStorage.Folder("automatic","vanilla")=="Aetherform/AutoRefits/Vanilla","Vanilla automatic folder is wrong");
        Check(RefitStorage.Folder("automatic","family")=="Aetherform/AutoRefits/YAB","YAB automatic folder is wrong");
        Check(RefitStorage.Folder("automatic","family","Rue")=="Aetherform/AutoRefits/YAB","Rue split from the YAB topology family");
        Check(RefitStorage.Folder("automatic","family","Future Body")=="Aetherform/AutoRefits/Future Body","New topology family was hardcoded to YAB");
        foreach(string source in new[]{"vanilla","family"})
            Check(RefitStorage.Folder("manual",source)=="Aetherform/Refits","Manual fits are inside the automatic subtree");
        Check(!RefitStorage.BodyValid("../escape")&&!RefitStorage.BodyValid("YAB/Medium")&&!RefitStorage.KindValid("unknown"),"Unsafe topology or kind accepted");
        var meta=new JsonObject();Check(RefitStorage.Stamp(meta,"automatic","family","Rue"),"Legacy automatic fit was not classified");
        Check(!RefitStorage.Stamp(meta,"automatic","family","YAB"),"Topology aliases caused repeated metadata writes");
        RefitStorage.Stamp(meta,"manual","family");RefitStorage.Stamp(meta,"automatic","family");
        Check(meta["AetherformFitKind"]!.GetValue<string>()=="manual","A manual fit moved into the disposable automatic subtree");
        string root=Path.Combine(Path.GetTempPath(),"af-storage-"+Guid.NewGuid().ToString("N"));Directory.CreateDirectory(root);
        try
        {
            File.WriteAllBytes(Path.Combine(root,"one.mdl"),[1,2,3]);
            var assetMeta=RefitModLayout.New("Test",Guid.NewGuid().ToString());
            var payload=RefitModLayout.EmptyData();payload["Files"]!["game"]="one.mdl";
            payload["AetherformAssetHashes"]=new JsonObject{["one.mdl"]=Convert.ToHexStringLower(SHA256.HashData([1,2,3]))};
            RefitModLayout.AddSize(assetMeta,"Medium | Medium",payload,"shape","rev");
            RefitModLayout.Write(root,assetMeta);string manifest=Path.Combine(root,"meta.json");var unchanged=File.GetLastWriteTimeUtc(manifest);
            using(var activeReader=new FileStream(manifest,FileMode.Open,FileAccess.Read,FileShare.Read))RefitModLayout.Write(root,assetMeta);
            Check(unchanged==File.GetLastWriteTimeUtc(manifest),"Refit layout rewrote metadata under an unchanged reader.");
            Check(!RefitStorage.HasManualEdits(assetMeta,root),"Unchanged generated model treated as edited");
            File.WriteAllBytes(Path.Combine(root,"one.mdl"),[4,5,6]);
            Check(RefitStorage.HasManualEdits(assetMeta,root),"Manually edited generated model was not protected");
        }
        finally{Directory.Delete(root,true);}
        Console.WriteLine("Refit folder separation, source topology families, stable manual classification and edited-asset protection passed.");
    }
}
