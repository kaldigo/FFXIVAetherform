using System.Text.Json;
using System.Text.Json.Nodes;
using System.Security.Cryptography;
using Aetherform.Geometry;

internal static class RefitStorageCheck
{
    internal static void Run()
    {
        void Check(bool value,string error){if(!value)throw new Exception(error);}
        static bool CanLayer(string json)
        {
            using var report=JsonDocument.Parse(json);
            return LayerDrape.CanLayerOverLegs(report.RootElement);
        }
        Check(CanLayer("{}"),"Missing connection report suppressed ordinary layering");
        Check(CanLayer("""{"connections":{"embedded":["_glv"]}}"""),"Integrated sleeves hid the leg slot");
        Check(!CanLayer("""{"connections":{"embedded":["_dwn"],"embeddedSkin":[]}}"""),"Covered legs requested a clearance drape");
        Check(!CanLayer("""{"connections":{"embedded":["_glv","_dwn","_sho"],"embeddedSkin":["_dwn"]}}"""),"One-piece outfit cleared its own hidden bottoms");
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
            var model=Path.Combine(root,"one.mdl");
            var top=new byte[LayerDrape.AlternateProfileLength*3/4];int cells=top.Length/3;
            var lower=new byte[cells*2];
            for(int i=0;i<8;i++)
            {
                top[i]=155;top[cells+i]=160;top[2*cells+i]=174;
                lower[i]=150;lower[cells+i]=167;
            }
            File.WriteAllText(model+".profile",Convert.ToBase64String(top));
            File.WriteAllBytes(model+".clearance.mdl",[7,8,9]);
            var size=RefitModLayout.SizeGroup(assetMeta)["Options"]![0]!.AsObject();
            Check(LayerOptions.Publish(assetMeta,size,root,"game",model),"Missing alternate drape");
            Check(!LayerOptions.Publish(assetMeta,size,root,"game",model),"Repeated publish changed the alternate");
            RefitModLayout.NormalizeGenerated(assetMeta);
            string? profile=LayerOptions.Read(assetMeta,"Medium | Medium","shape",root);
            Check(LayerOptions.HasAlternate(assetMeta,"Medium | Medium","shape",root),"Missing saved clearance model");
            Check(!LayerOptions.HasAlternate(assetMeta,"Medium | Medium","other",root),"Wrong body matched");
            Check(LayerDrape.Needed(profile,Convert.ToBase64String(lower)),"Missed garment overlap");
            Check(!LayerDrape.Needed(profile,null),"Bare legs requested clearance");
            // Normalization replaces the group with copies of its options.
            size=RefitModLayout.SizeGroup(assetMeta)["Options"]!.AsArray().OfType<JsonObject>()
                .Single(row=>row["Name"]?.GetValue<string>()=="Medium | Medium");
            var plain=new LayerOptions.Equipment(profile!,null);
            var belt=new LayerOptions.Equipment(Convert.ToBase64String(lower),Convert.ToBase64String(new byte[lower.Length]));
            Check(plain.NeedsClearance(belt),"A visible belt failed to request clearance");
            string cap=LayerOptions.CacheProfile(new(profile!,[7,8,9]),true);
            File.WriteAllText(model+".profile",cap);
            Check(LayerOptions.Publish(assetMeta,size,root,"game",model),"Coverage metadata was dropped");
            Check(!LayerOptions.Publish(assetMeta,size,root,"game",model),"Unchanged coverage was republished");
            var reloaded=JsonNode.Parse(assetMeta.ToJsonString())!.AsObject();
            RefitModLayout.NormalizeGenerated(reloaded);
            var tucked=LayerOptions.ForEquipment(reloaded,"Medium | Medium","shape",root)!;
            Check(tucked.Profile==profile && !tucked.NeedsClearance(belt),"Hidden belt changed the natural drape");
            Check(tucked.NeedsClearance(belt with {WaistData=null}),"A legacy lower lost full support");
            // A tagged waist submesh can hang well below the belt. Hidden
            // triangles must not mask a *visible* layer in the same rows.
            var deepTop=new byte[top.Length];var skirt=new byte[lower.Length];
            int row=cells/2;
            for(int i=row;i<row+8;i++)
            {
                deepTop[i]=155;deepTop[cells+i]=160;deepTop[2*cells+i]=174;
                skirt[i]=150;skirt[cells+i]=167;
            }
            var deep=Convert.ToBase64String(deepTop);
            var hanging=new LayerOptions.Equipment(Convert.ToBase64String(skirt),belt.WaistData);
            Check((plain with {Profile=deep}).NeedsClearance(hanging),"Exposed lower panel was ignored");
            var covering=tucked with {Profile=deep};
            Check(!covering.NeedsClearance(hanging),"Hidden lower panel requested clearance at thigh height");
            for(int i=row;i<row+8;i++)skirt[cells+i]=161;
            Check(covering.NeedsClearance(hanging with {WaistData=Convert.ToBase64String(skirt)}),
                "Hidden panel suppressed a visible lower layer");
            Check(LayerOptions.HasAlternate(assetMeta,"Medium | Medium","shape",root),"Coverage hid the alternate option");
            File.WriteAllText(model+".profile",profile!);
            Check(LayerOptions.Publish(assetMeta,size,root,"game",model),"Old coverage flag was retained");
            Check(LayerOptions.ForEquipment(assetMeta,"Medium | Medium","shape",root)!.NeedsClearance(belt),
                "Replaced top still hides the belt");
            byte[] buried=(byte[])lower.Clone();
            for(int i=0;i<8;i++)buried[i]=156;
            Check(!LayerDrape.Needed(profile,Convert.ToBase64String(buried)),"Inside return mistaken for a new overlap");
            var unbelted=new LayerDrape.Result(belt.Profile,null){CoveredWaist=belt.WaistData};
            Check(LayerOptions.CacheProfile(unbelted,false)==belt.Profile+"\n"+belt.WaistData,"Lower coverage was lost");
            for(int i=0;i<8;i++)lower[cells+i]=158;
            Check(LayerDrape.Needed(profile,Convert.ToBase64String(lower)),"Missed tight moving pair");
            for(int i=0;i<8;i++)lower[cells+i]=157;
            Check(!LayerDrape.Needed(profile,Convert.ToBase64String(lower)),"Sufficient movement margin");
            for(int i=0;i<8;i++)lower[cells+i]=144;
            Check(!LayerDrape.Needed(profile,Convert.ToBase64String(lower)),"Clear pair requested clearance");
            Check(!RefitStorage.HasManualEdits(assetMeta,root),"Clearance asset classified as an edit");
            var clearance=Directory.GetFiles(Path.Combine(root,"aetherform","clearance"),"*.mdl").Single();
            using(var busy=new FileStream(clearance,FileMode.Open,FileAccess.ReadWrite,FileShare.None))
            {
                Check(!RefitStorage.TryHasManualEdits(assetMeta,root,out _),"A busy clearance file was classified prematurely.");
                LayerOptions.Publish(assetMeta,size,root,"game",model);
            }
            Check(RefitStorage.TryHasManualEdits(assetMeta,root,out var edited)&&!edited,"An unchanged asset stayed blocked.");
            File.WriteAllBytes(clearance,[9,8,7]);
            LayerOptions.Publish(assetMeta,size,root,"game",model);
            Check(RefitStorage.TryHasManualEdits(assetMeta,root,out edited)&&edited&&File.ReadAllBytes(clearance).SequenceEqual(new byte[]{9,8,7}),
                "Republication lost a hand-edited clearance file.");
            File.WriteAllBytes(clearance,[7,8,9]);
            File.WriteAllBytes(Path.Combine(root,"one.mdl"),[4,5,6]);
            Check(RefitStorage.HasManualEdits(assetMeta,root),"Manually edited generated model was not protected");
        }
        finally{Directory.Delete(root,true);}
        Console.WriteLine("Refit folder separation, source topology families, stable manual classification and edited-asset protection passed.");
    }
}
