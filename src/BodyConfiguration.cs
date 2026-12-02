using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using System.Security.Cryptography;
using System.Text;

namespace Aetherform;

internal sealed class BodyConfiguration
{
    internal const string NotePrefix = "Applied by Aetherform: ";
    internal sealed record Group(string Name, int Page, bool Multiple, string[] Options, string[] Defaults);
    internal sealed record Migration(Dictionary<string,List<string>> Choices, string[] Changes);
    internal Group[] Groups { get; }

    internal BodyConfiguration(JsonObject meta)
    {
        Groups = meta["Groups"]!.AsArray().OfType<JsonObject>()
            .Where(g => !g["Name"]!.GetValue<string>().StartsWith(NotePrefix, StringComparison.Ordinal) && !g["Name"]!.GetValue<string>().StartsWith("Aetherform managed:", StringComparison.Ordinal))
            .Select(g =>
            {
                string name = g["Name"]!.GetValue<string>();
                bool multi = g["Type"]?.GetValue<string>() is "Multi" or "Combining" or "Imc";
                if (g["Type"]?.GetValue<string>() is not ("Single" or "Multi" or "Combining" or "Imc"))
                    throw new InvalidDataException("Unsupported body control: " + name);
                var options = g["Options"]!.AsArray().Select(o => o!["Name"]!.GetValue<string>()).ToArray();
                ulong value = ulong.Parse(g["DefaultSettings"]?.ToJsonString() ?? "0",System.Globalization.CultureInfo.InvariantCulture);
                string[] defaults = options.Where((_,i) => multi ? i < 64 && (value & (1UL << i)) != 0 : (ulong)i == value).Where(o=>o!="None" && o!=BodySelection.Game).ToArray();
                options = options.Where(o => o != "None" && o != BodySelection.Game).ToArray();
                if (options.Length == 0) throw new InvalidDataException("No body choices for " + name);
                if (!multi && defaults.Length == 0) defaults = [options[0]];
                return new Group(name, (g["Page"]?.GetValue<int>() ?? 0) < 2 ? 0 : 1, multi, options, defaults);
            }).ToArray();
    }

    private static string[] Words(string value) => Regex.Matches(value.ToLowerInvariant().Replace("thich","thick",StringComparison.Ordinal), @"[a-z0-9]+").Select(m=>m.Value).Where(w=>w is not ("yiggle" or "standard")).ToArray();
    private static int? Size(string value)
    {
        var sizes = new[] {"XS", "Small", "Medium", "Large"};
        for (int i=0;i<sizes.Length;i++) if (Regex.IsMatch(value,@"\b"+sizes[i]+@"\b",RegexOptions.IgnoreCase)) return i;
        return null;
    }
    private static string? Closest(Group group,string choice)
    {
        if (choice == "None") return null;
        string upgraded = BodySetup.UpgradeOption(group.Name,choice);
        if (group.Options.Contains(upgraded)) return upgraded;
        var canonical=group.Options.Where(o=>Words(o).SequenceEqual(Words(choice))).ToArray();
        if(canonical.Length==1)return canonical[0];
        if (!group.Name.StartsWith("Chest - ",StringComparison.Ordinal) && !group.Name.StartsWith("Legs - ",StringComparison.Ordinal)) return null;
        int? size = Size(choice); if (size == null) return null;
        string[] traits=Words(choice).Where(w=>w is not ("xs" or "small" or "medium" or "large")).ToArray();
        // Keep Buff and A/B/C anatomy where available before comparing size.
        return group.Options.Where(o=>Size(o)!=null).OrderBy(o=>traits.Except(Words(o)).Count()*100 +
            Words(o).Except(traits).Count(w=>w is not ("xs" or "small" or "medium" or "large"))*100 + Math.Abs(Size(o)!.Value-size.Value))
            .ThenBy(o=>o,StringComparer.Ordinal).FirstOrDefault();
    }
    internal Migration Migrate(IReadOnlyDictionary<string,List<string>> previous)
    {
        var choices = new Dictionary<string,List<string>>();var changes=new List<string>();
        foreach(var group in Groups)
        {
            if (!previous.TryGetValue(group.Name,out var old)) { choices[group.Name]=group.Defaults.ToList();continue; }
            var selected=old.Select(o=>group.Options.Contains(o)?o:Closest(group,o)).OfType<string>().Distinct().ToList();
            if (!group.Multiple && selected.Count==0) selected=group.Defaults.ToList();
            if (!group.Multiple) selected=selected.Take(1).ToList();
            choices[group.Name]=selected;
            if (!old.Order().SequenceEqual(selected.Order())) changes.Add(group.Name+": "+string.Join(" + ",old)+" -> "+(selected.Count==0?"Off":string.Join(" + ",selected)));
        }
        foreach(string key in new[]{BodySelection.Smallclothes,BodySelection.Emperors})
        {
            bool enabled=BodySelection.Enabled(previous,key);
            if(!previous.ContainsKey(key))
            {
                var matching=previous.Where(p=>BodySelection.Replacement(p.Key)==key).ToArray();
                if(matching.Length>0 && matching.All(p=>p.Value.Count==1 && p.Value[0] is "None" or BodySelection.Game))enabled=false;
            }
            choices[key]=[enabled?"On":"Off"];
        }
        return new(choices,changes.ToArray());
    }
    internal static Dictionary<string,List<string>> Copy(IReadOnlyDictionary<string,List<string>> choices)=>choices.ToDictionary(p=>p.Key,p=>p.Value.ToList());
    internal JsonObject Summarize(JsonObject meta, IReadOnlyDictionary<Guid,Dictionary<string,List<string>>> profiles, IReadOnlyDictionary<Guid,string> names)
    {
        var result=(JsonObject)meta.DeepClone();BodySelection.EnsureReplacementOptions(result);var groups=result["Groups"]!.AsArray();
        foreach(var old in groups.OfType<JsonObject>().Where(g=>g["Name"]!.GetValue<string>().StartsWith(NotePrefix,StringComparison.Ordinal)).ToArray())groups.Remove(old);
        foreach(var (id,profile) in profiles.OrderBy(p=>p.Key))
        {
            if (!names.TryGetValue(id,out var collection)) continue;
            var normalized=Migrate(profile).Choices;
            foreach(var group in Groups)
            {
                var selected=normalized[group.Name];
                string identity="af-body-note|"+id+"|"+group.Name;
                groups.Add(new JsonObject
                {
                    ["Id"]=new Guid(SHA256.HashData(Encoding.UTF8.GetBytes(identity)).AsSpan(0,16)).ToString(),
                    ["Name"]=NotePrefix+collection+" ["+id.ToString("N")[..8]+"] / "+group.Name,["Type"]="Single",["Page"]=3,["Priority"]=0,["DefaultSettings"]=0,
                    ["Description"]="Applied choices for collection "+id+". Configure in /aetherform.",
                    ["Options"]=new JsonArray(new JsonObject{["Name"]=BodySelection.Replacement(group.Name) is {} replacement&&!BodySelection.Enabled(normalized,replacement)?"Game body (saved: "+string.Join(" + ",selected)+")":selected.Count==0?"Off":string.Join(" + ",selected)})
                });
            }
        }
        var pages=result["PageNames"] as JsonObject;
        if(pages==null) result["PageNames"]=pages=new JsonObject();
        pages["3"]="Applied settings";
        return result;
    }
    internal static void Commit(string path,JsonObject meta,Action apply,Action rollback)
    {
        byte[] old=File.ReadAllBytes(path);
        void Write(byte[] data){string temp=path+".af-settings.tmp";try{File.WriteAllBytes(temp,data);File.Move(temp,path,true);}finally{File.Delete(temp);}}
        try {Write(Encoding.UTF8.GetBytes(meta.ToJsonString(new(){WriteIndented=true})));apply();}
        catch {Write(old);rollback();throw;}
    }
}
