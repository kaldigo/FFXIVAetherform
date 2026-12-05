using Aetherform;
using System.Text.Json.Nodes;

internal static class WardrobeContractCheck
{
    internal static void Run()
    {
        if(!WardrobeContract.ValidContext("Aetherloom.Live",0)||!WardrobeContract.ValidContext("Aetherloom.Preview",447)
            ||WardrobeContract.ValidContext("Aetherloom.Live",1)||WardrobeContract.ValidContext("Aetherloom.Preview",0)
            ||WardrobeContract.ValidContext("Other.Plugin",447))throw new Exception("Wardrobe actor scope changed.");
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
