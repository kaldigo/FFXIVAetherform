using System.Text.Json;
namespace Aetherform;
internal static class IntegrationIds
{
    internal const string Stripe="aetherform.integration.aetherstripe", Tuft="aetherform.integration.aethertuft";
    internal const string Marker="aetherform.integration.json";
    internal static readonly string[] All=[Stripe,Tuft];
    internal static string Name(string id)=>id==Stripe?"Aetherstripe":"Aethertuft";
    internal sealed record MarkerData(int Schema,string Id,Guid Instance);
    internal static string? Read(string folder)
    {
        try{var item=JsonSerializer.Deserialize<MarkerData>(File.ReadAllBytes(Path.Combine(folder,Marker)),new JsonSerializerOptions{PropertyNameCaseInsensitive=true});return item is {Schema:1}&&All.Contains(item.Id)?item.Id:null;}
        catch(Exception ex)when(ex is IOException or JsonException or UnauthorizedAccessException){return null;}
    }
    internal static Guid? Identity(string folder)
    {
        try{var item=JsonSerializer.Deserialize<MarkerData>(File.ReadAllBytes(Path.Combine(folder,Marker)),new JsonSerializerOptions{PropertyNameCaseInsensitive=true});return item is {Schema:1}&&item.Instance!=Guid.Empty?item.Instance:null;}
        catch(Exception ex)when(ex is IOException or JsonException or UnauthorizedAccessException){return null;}
    }
    internal static void Link(string folder,string id,bool renew=false)
    {
        if(!All.Contains(id))throw new InvalidDataException("Unknown integration identity.");
        string path=Path.Combine(folder,Marker);
        if(File.Exists(path)&&Read(folder)!=id)throw new InvalidDataException("That mod already has another integration identity.");
        File.WriteAllText(path,JsonSerializer.Serialize(new MarkerData(1,id,renew?Guid.NewGuid():Identity(folder)??Guid.NewGuid()),new JsonSerializerOptions{WriteIndented=true}));
    }
}
