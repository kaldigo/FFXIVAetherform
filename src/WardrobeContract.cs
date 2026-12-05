using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;

namespace Aetherform;

internal static class WardrobeContract
{
    // Penumbra's booleans mean IGNORE inheritance/temporary settings, not include them.
    internal static T EffectiveSettings<T>(Guid source,Func<Guid,bool,bool,int,T> read)=>read(source,false,false,0);
    internal static Guid CreatedPreview((int Code,Guid Collection) result)
    {
        if(result.Code!=0 || result.Collection==Guid.Empty)
            throw new InvalidDataException($"Penumbra preview collection creation failed (code {result.Code}, ID {result.Collection}).");
        return result.Collection;
    }
    internal static bool PreviewDeleted(int code)=>code is 0 or 1 or 2;
    internal static void RequirePreviewTarget(Guid source,Guid target)
    {
        if(target==Guid.Empty || target==source)
            throw new InvalidDataException("Refusing to write preview resources to the source or empty collection.");
    }
    internal sealed record Control(string Key,string Label,string Kind,string Value,string[] Choices);
    internal static Control[] Controls(JsonObject meta,string identity)
    {
        var controls=new List<Control>();
        foreach(var group in (meta["Groups"] as JsonArray??[]).OfType<JsonObject>())
        {
            string name=group["Name"]!.GetValue<string>();var options=group["Options"]!.AsArray().OfType<JsonObject>().ToArray();
            if(!name.StartsWith("[AL]",StringComparison.OrdinalIgnoreCase) && !options.Any(o=>o["Name"]!.GetValue<string>().StartsWith("[AL]",StringComparison.OrdinalIgnoreCase)))continue;
            string Friendly(string value)=>value.StartsWith("[AL]",StringComparison.OrdinalIgnoreCase)?value[4..].Trim():value;
            ulong selected=group["DefaultSettings"]?.GetValue<ulong>()??0;
            if(group["Type"]?.GetValue<string>()=="Single")
            {
                var names=options.Select(o=>o["Name"]!.GetValue<string>()).ToArray();
                controls.Add(new(SettingKey(identity,name,null),Friendly(name),"Choice",names.ElementAtOrDefault((int)Math.Min(selected,int.MaxValue))??names.FirstOrDefault()??"",names));
            }
            else foreach(var (option,index) in options.Select((o,i)=>(o,i)))
            {
                string value=option["Name"]!.GetValue<string>();if(!value.StartsWith("[AL]",StringComparison.OrdinalIgnoreCase))continue;
                controls.Add(new(SettingKey(identity,name,value),Friendly(value),"Toggle",index<64&&(selected&(1UL<<index))!=0?"true":"false",[]));
            }
        }
        return controls.ToArray();
    }
    internal static bool ValidContext(string context,int actor)=>context switch
    {"Aetherloom.Live"=>actor==0,"Aetherloom.Preview"=>actor is >=200 and <440,_=>false};
    internal static bool PreviewIdentity(string name)=>name.StartsWith("Aetherloom Preview",StringComparison.Ordinal)
        && name.Length==26 && name[18..].All(c=>c is >= 'a' and <= 'z');
    internal static string SettingKey(string sourceIdentity,string group,string? option)=>
        Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(sourceIdentity+"|"+group+"|"+option)));
}
