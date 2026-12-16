using System.Text.Json;
namespace Aetherform;

internal sealed class NailColors
{
    public string Finger1{get;set;}="#B18E8A";public string Finger2{get;set;}="#56354D";
    public string Toe1{get;set;}="#B18E8A";public string Toe2{get;set;}="#56354D";
}
internal sealed class IntegrationChoice
{
    public bool Managed{get;set;}
    public bool Enabled{get;set;}
    public string ModIdentity{get;set;}="";
    public string Choice{get;set;}="";
}
internal sealed class AetherPreset
{
    public Guid Id{get;set;}=Guid.NewGuid();
    public string Name{get;set;}="Default";
    public Dictionary<string,List<string>> Body{get;set;}=[];
    public Dictionary<string,string> Shapes{get;set;}=[];
    public int[] Physics{get;set;}=[];
    public bool Refits{get;set;}=true;
    public bool LibraryRefits{get;set;}=true;
    public NailColors Nails{get;set;}=new();
    public Aetherform.Geometry.BodyGeometryMorph? Customise{get;set;}
    // Recovery-only legacy choices; native appearance never applies these.
    public Dictionary<string,IntegrationChoice> Integrations{get;set;}=[];
    public Dictionary<string,OverlayChoice> Overlays{get;set;}=[];
    public List<string> OverlayOrder{get;set;}=[];
    // Null preserves the former plugin-wide value for existing saved presets.
    public bool? HighlightTips{get;set;}
    internal AetherPreset Copy()=>JsonSerializer.Deserialize<AetherPreset>(JsonSerializer.Serialize(this))!;
    internal string Revision=>JsonSerializer.Serialize(this);
    internal IntegrationChoice Integration(string id)
    {if(!Integrations.TryGetValue(id,out var choice))Integrations[id]=choice=new();return choice;}
}
internal sealed class PresetBook
{
    public Dictionary<Guid,AetherPreset> Items{get;set;}=[];
    public Dictionary<Guid,Guid?> Assignments{get;set;}=[];
    public int RefitPriority{get;set;}=-1;
    public MiqoteOptions Miqote{get;set;}=new();
    public Guid Selected{get;set;}
    public bool Migrated{get;set;}
    public bool LibraryDefaultsMigrated{get;set;}
    internal AetherPreset Add(string name,AetherPreset? source=null)
    {
        name=name.Trim();if(name.Length==0||Items.Values.Any(p=>p.Name.Equals(name,StringComparison.OrdinalIgnoreCase)))throw new InvalidDataException("Choose a unique preset name.");
        var preset=source?.Copy()??new();preset.Id=Guid.NewGuid();preset.Name=name;Items.Add(preset.Id,preset);Selected=preset.Id;return preset;
    }
    internal void Remove(Guid id,Guid? replacement)
    {
        if(Items.Count<=1)throw new InvalidDataException("Keep at least one preset.");
        if(replacement==id || replacement.HasValue&&!Items.ContainsKey(replacement.Value))throw new InvalidDataException("Choose another preset or Disabled.");
        foreach(var key in Assignments.Where(p=>p.Value==id).Select(p=>p.Key).ToArray())Assignments[key]=replacement;
        Items.Remove(id);if(Selected==id)Selected=replacement??Items.Keys.First();
    }
    internal bool HasReferences(Guid id)=>Assignments.Values.Contains(id);
}
