using System.Text.Json.Nodes;

namespace Aetherform;

public sealed partial class Plugin
{
    private sealed record IntegrationMod(string Family,string Directory,string Name,string Identity,Dictionary<string,string[]> Groups);
    private IntegrationMod[] integrationMods=[];
    private Dictionary<string,string> installedIntegrationChoices=[];
    private string integrationScanKey="";
    private static string IntegrationGroup(string id)=>id==IntegrationIds.Stripe?"Face and body mark color":"Ear tips";
    private void ScanIntegrations(string root,Dictionary<string,string> mods)
    {
        string key=root+string.Join("|",mods.OrderBy(p=>p.Key).Select(p=>p.Key+"="+p.Value));
        if(key==integrationScanKey)return;
        installedIntegrationChoices=mods;
        var found=new List<IntegrationMod>();
        foreach(var (directory,name) in mods)
        {
            string folder=Path.Combine(root,directory);string? family=IntegrationIds.Read(folder);
            if(family==null)family=IntegrationIds.All.FirstOrDefault(id=>name.Contains(IntegrationIds.Name(id),StringComparison.OrdinalIgnoreCase));
            if(family==null)continue;
            var groups=new Dictionary<string,string[]>();
            try
            {
                groups=IntegrationGroups(folder);
                found.Add(new(family,directory,name,IntegrationIds.Identity(folder)?.ToString("N")??"unlinked:"+directory,groups));
            }
            catch(Exception ex)when(ex is IOException or System.Text.Json.JsonException){log.Warning(ex,"Could not inspect integration {Mod}",name);}
        }
        integrationMods=found.ToArray();integrationScanKey=key;
    }
    private static Dictionary<string,string[]> IntegrationGroups(string folder)
    {
        var meta=JsonNode.Parse(File.ReadAllBytes(Path.Combine(folder,"meta.json")))!.AsObject();
        var nodes=meta["Groups"] is JsonArray array?array.OfType<JsonObject>():Directory.EnumerateFiles(folder,"group_*.json").Select(file=>JsonNode.Parse(File.ReadAllBytes(file))!.AsObject());
        var groups=new Dictionary<string,string[]>();
        foreach(var group in nodes)if(group["Name"] is {} label&&group["Options"] is JsonArray options)groups[label.GetValue<string>()]=options.Select(o=>o!["Name"]!.GetValue<string>()).ToArray();
        return groups;
    }
    private IntegrationMod? LinkedMod(string id,IntegrationChoice choice)
    {
        var candidates=integrationMods.Where(m=>m.Family==id&&m.Identity==choice.ModIdentity).ToArray();
        return candidates.Length==1?candidates[0]:null;
    }
    private void LinkIntegration(string id,string directory)
    {
        string root=pi.GetIpcSubscriber<string>("Penumbra.GetModDirectory").InvokeFunc();
        var candidate=integrationMods.FirstOrDefault(m=>m.Family==id&&m.Directory==directory)??new IntegrationMod(id,directory,installedIntegrationChoices[directory],"unlinked:"+directory,IntegrationGroups(Path.Combine(root,directory)));
        if(!candidate.Groups.ContainsKey(IntegrationGroup(id)))throw new InvalidDataException("The selected mod does not have the expected integration controls.");
        bool duplicate=integrationMods.Count(m=>m.Identity==candidate.Identity)>1;
        string folder=Path.Combine(root,directory);IntegrationIds.Link(folder,id,duplicate);
        string identity=IntegrationIds.Identity(folder)!.Value.ToString("N");
        if(duplicate)
        {
            // Explicit linking identifies the intended original copy. Keep every saved reference
            // and pre-takeover snapshot attached to that selected copy after renewing its UUID.
            foreach(var preset in profiles.Presets.Items.Values.Concat(editBook!.Items.Values))
                if(preset.Integrations.TryGetValue(id,out var linked)&&linked.ModIdentity==candidate.Identity)linked.ModIdentity=identity;
            foreach(var (key,snapshot) in profiles.IntegrationBackups.Where(p=>p.Key.EndsWith("/"+candidate.Identity,StringComparison.Ordinal)).ToArray())
            {profiles.IntegrationBackups.Remove(key);profiles.IntegrationBackups[key[..(key.Length-candidate.Identity.Length)]+identity]=snapshot;}
            Save();
        }
        Editing.Integration(id).ModIdentity=identity;
        var choices=candidate.Groups[IntegrationGroup(id)];
        if(!choices.Contains(Editing.Integration(id).Choice))Editing.Integration(id).Choice=choices.FirstOrDefault()??"";
        integrationScanKey="";ScanIntegrations(root,pi.GetIpcSubscriber<Dictionary<string,string>>("Penumbra.GetModList").InvokeFunc());
    }
    private void ValidateIntegration(string id,IntegrationChoice choice)
    {
        if(!choice.Managed)return;
        var mod=LinkedMod(id,choice)??throw new InvalidDataException("Link a unique installed "+IntegrationIds.Name(id)+" mod on Integrations.");
        if(!choice.Enabled)return;
        if(!mod.Groups.TryGetValue(IntegrationGroup(id),out var options)||!options.Contains(choice.Choice))throw new InvalidDataException("Choose a valid "+IntegrationIds.Name(id)+" option on Body detail.");
        if(id==IntegrationIds.Tuft&&(!mod.Groups.TryGetValue("Earring fit",out var fits)||!fits.Contains("Aetherform / YAS / IVCS skeleton")))throw new InvalidDataException("Aethertuft is missing its compatible skeleton fit.");
    }
    private void ApplyIntegrations(Guid collection,AetherPreset preset)
    {
        var desired=new HashSet<string>();
        foreach(string id in IntegrationIds.All)
        {
            var choice=preset.Integration(id);if(!choice.Managed)continue;
            var mod=LinkedMod(id,choice)!;string key=collection.ToString("N")+"/"+mod.Identity;desired.Add(key);
            if(!profiles.IntegrationBackups.ContainsKey(key))profiles.IntegrationBackups[key]=ReadMod(collection,mod.Directory);
            if(choice.Enabled)
            {
                SetOption(collection,mod.Directory,IntegrationGroup(id),[choice.Choice]);
                if(id==IntegrationIds.Tuft)SetOption(collection,mod.Directory,"Earring fit",["Aetherform / YAS / IVCS skeleton"]);
            }
            SetMod(collection,mod.Directory,choice.Enabled);
        }
        ReleaseIntegrations(collection,desired);
    }
    private void ReleaseIntegrations(Guid collection,HashSet<string>? keep=null)
    {
        string prefix=collection.ToString("N")+"/";
        foreach(var (key,snapshot) in profiles.IntegrationBackups.Where(p=>p.Key.StartsWith(prefix,StringComparison.Ordinal)&&!(keep?.Contains(p.Key)??false)).ToArray())
        {
            var candidates=integrationMods.Where(m=>m.Identity==key[prefix.Length..]).ToArray();
            if(candidates.Length!=1)throw new InvalidDataException("Cannot restore an integration: its linked mod is missing or duplicated.");
            RestoreMod(collection,candidates[0].Directory,snapshot);profiles.IntegrationBackups.Remove(key);
        }
    }
}
