using Aetherform;
using System.Text.Json.Nodes;

internal static class WardrobeContractCheck
{
    internal static void Run()
    {
        var source=Guid.NewGuid();
        var effective=WardrobeContract.EffectiveSettings(source,(Guid id,bool ignoreInheritance,bool ignoreTemporary,int key)=>
            (Id:id,Inherited:!ignoreInheritance,Temporary:!ignoreTemporary,Key:key));
        if(effective.Id!=source || !effective.Inherited || !effective.Temporary || effective.Key!=0)
            throw new Exception("Penumbra's negative flags excluded inherited or temporary source settings.");
        string path=Path.Combine(Path.GetTempPath(),"aetherform-preview-ledger-"+Guid.NewGuid()+".json");
        try
        {
            var id=Guid.NewGuid();var ledger=new WardrobePreviewLedger(path);ledger.Track(id);
            ledger=new(path);if(!ledger.Owned.Contains(id))throw new Exception("Interrupted preview lost its cleanup ownership.");
            try{ledger.Delete(id,_=>throw new IOException("Simulated Penumbra unavailability"));}catch(IOException){}
            if(!new WardrobePreviewLedger(path).Owned.Contains(id))throw new Exception("Failed deletion lost its retry record.");
            bool refused=false;try{ledger.Delete(Guid.NewGuid(),_=>throw new Exception("Deleted an unowned collection"));}catch(InvalidOperationException){refused=true;}
            if(!refused)throw new Exception("Cleanup accepted an unowned collection.");
            ledger.Delete(id,_=>{});if(File.Exists(path)||ledger.Owned.Length!=0)throw new Exception("Successful cleanup left a preview journal behind.");
        }
        finally{File.Delete(path);File.Delete(path+".tmp");}
        if(!WardrobeContract.ValidContext("Aetherloom.Live",0)||!WardrobeContract.ValidContext("Aetherloom.Preview",200)||!WardrobeContract.ValidContext("Aetherloom.Preview",439)
            ||WardrobeContract.ValidContext("Aetherloom.Live",1)||WardrobeContract.ValidContext("Aetherloom.Preview",0)
            ||WardrobeContract.ValidContext("Aetherloom.Preview",199)||WardrobeContract.ValidContext("Aetherloom.Preview",440)||WardrobeContract.ValidContext("Aetherloom.Preview",447)
            ||WardrobeContract.ValidContext("Other.Plugin",447))throw new Exception("Wardrobe actor scope changed.");
        if(!WardrobeContract.PreviewIdentity("Aetherloom Previewabcdefgh") || WardrobeContract.PreviewIdentity("Aetherloom Preview")
            ||WardrobeContract.PreviewIdentity("Actual Player")||WardrobeContract.PreviewIdentity("Aetherloom Preview12345678"))throw new Exception("Unowned character identities could receive preview overrides.");
        var before=WardrobeContract.SettingKey("source-mod-uuid","Options","[AL] Hide sleeves");
        var after=WardrobeContract.SettingKey("source-mod-uuid","Options","[AL] Hide sleeves");
        if(before!=after || before==WardrobeContract.SettingKey("different-source","Options","[AL] Hide sleeves")
            ||before==WardrobeContract.SettingKey("source-mod-uuid","Options","[AL] Shape changes"))
            throw new Exception("Pending gear settings lost their stable source identity.");
        var pending=JsonNode.Parse("""{"AetherformRefittedGamePaths":["chara/equipment/e0001/model/c0201e0001_top.mdl"],"Groups":[{"Name":"Trim","Type":"Single","DefaultSettings":1,"Options":[{"Name":"[AL] Show"},{"Name":"[AL] Hide"}]},{"Name":"Details","Type":"Multi","DefaultSettings":1,"Options":[{"Name":"[AL] Shape changes"},{"Name":"[AL] Hide sleeves"}]},{"Name":"Unrelated","Type":"Single","Options":[{"Name":"Normal"}]}]}""")!.AsObject();
        var options=WardrobeContract.Controls(pending,"source");
        if(options.Length!=3 || options[0].Kind!="Choice" || options[0].Value!="[AL] Hide" || options[0].Label!="Trim"
            || options[1].Value!="true" || options[2].Value!="false")throw new Exception("Pending single/multiple refit settings did not preserve their definitions and defaults.");
        Console.WriteLine("Wardrobe actor isolation and pending setting identity checks passed.");
    }
}
