using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Aetherform;

internal static class BodySelection
{
    internal const string Game = "Use game body";
    internal const string Smallclothes = "Replace Smallclothes";
    internal const string Emperors = "Replace Emperor's";
    internal static readonly string[] Sizes = ["XS","Small","Medium","Large"];
    internal static bool IsPart(string name) => new[]{"Chest - ","Legs - ","Hands - ","Feet - "}.Any(p=>name.StartsWith(p,StringComparison.Ordinal));
    internal static string? Replacement(string name)=>!IsPart(name)?null:name.EndsWith("Smallclothes",StringComparison.Ordinal)?Smallclothes:Emperors;
    internal static bool Enabled(IReadOnlyDictionary<string,List<string>> choices,string key)=>!choices.TryGetValue(key,out var values)||!values.Contains("Off");
    internal static string Clean(string option)=>option.StartsWith("Yiggle - ",StringComparison.Ordinal)?option[9..]:option;
    internal static string Size(string option)=>Sizes.FirstOrDefault(s=>Regex.IsMatch(option,@"\b"+s+@"\b"))??"Medium";
    internal static string Anatomy(string option)=>Regex.Match(option,@" - ([ABC])$") is {Success:true} match?match.Groups[1].Value:"B";
    internal static string Pick(IReadOnlyDictionary<string,List<string>> choices,string part)=>choices.GetValueOrDefault(part+" - Smallclothes")?.FirstOrDefault()??"";
    internal static string[] Options(BodyConfiguration catalog,string part)=>catalog.Groups.FirstOrDefault(g=>g.Name==part+" - Smallclothes")?.Options??[];
    internal static void Set(BodyConfiguration catalog,Dictionary<string,List<string>> choices,string part,string option)
    {
        foreach(var group in catalog.Groups.Where(g=>g.Name.StartsWith(part+" - ",StringComparison.Ordinal)))
        {
            if(!group.Options.Contains(option))throw new InvalidDataException("This body choice is unavailable for both outfit replacements.");
            choices[group.Name]=[option];
        }
    }
    internal static void Unify(BodyConfiguration catalog,Dictionary<string,List<string>> choices)
    {
        foreach(string part in new[]{"Chest","Legs","Hands","Feet"})
        {string option=Pick(choices,part);if(option.Length>0&&catalog.Groups.Where(g=>g.Name.StartsWith(part+" - ",StringComparison.Ordinal)).All(g=>g.Options.Contains(option)))Set(catalog,choices,part,option);}
    }
    internal static void EnsureReplacementOptions(JsonObject meta)
    {
        foreach(var group in meta["Groups"]!.AsArray().OfType<JsonObject>().Where(g=>IsPart(g["Name"]!.GetValue<string>())))
        {
            var options=group["Options"]!.AsArray();
            if(options.OfType<JsonObject>().Any(o=>o["Name"]?.GetValue<string>()==Game))continue;
            options.Add(new JsonObject{["Name"]=Game,["Description"]="Controlled by the replacement checkboxes in /aetherform.", ["Files"]=new JsonObject()});
        }
    }
    internal static Dictionary<string,List<string>> ToMod(BodyConfiguration catalog,IReadOnlyDictionary<string,List<string>> choices)=>catalog.Groups.ToDictionary(g=>g.Name,
        g=>Replacement(g.Name) is {} key&&!Enabled(choices,key)?new List<string>{Game}:choices.GetValueOrDefault(g.Name)?.ToList()??g.Defaults.ToList());
}
