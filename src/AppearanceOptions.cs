using System.Globalization;
using System.Numerics;

namespace Aetherform;

internal enum AppearanceScope { Off, Self, Everyone }
internal enum OverlayMethod { Texture, Shader }

// Legacy scopes remain readable for migration. Active targets are persistent IDs.
internal sealed class MiqoteOptions
{
    internal MiqoteOptions Copy()=>new()
    {
        Tails=Tails,Ears=Ears,ReplacementEars=ReplacementEars,HighlightTips=HighlightTips,
        TailCollections=TailCollections?.ToList(),EarCollections=EarCollections?.ToList()
    };
    public AppearanceScope Tails { get; set; }
    public AppearanceScope Ears { get; set; }
    public List<Guid>? TailCollections { get; set; }
    public List<Guid>? EarCollections { get; set; }
    public bool ReplacementEars { get; set; } = true;
    public bool HighlightTips { get; set; }
}

internal sealed class OverlayChoice
{
    public bool Enabled { get; set; }
    public string Color { get; set; } = "Hair";
    public string Custom { get; set; } = "#956556";
    // Additional ink colours; Custom remains the first colour for old presets/IPC.
    public List<string> CustomColors { get; set; } = [];
}

internal sealed class OverlayDefinition
{
    public string Id { get; set; } = "";
    public string Name { get; set; } = "";
    public string SharedPalette { get; set; } = "";
    public OverlayMethod Method { get; set; }
    public Dictionary<string, string> Colors { get; set; } = [];
    // Material path -> one-channel AF mask. Coverage is asset data, not a UI setting.
    public Dictionary<string, string> Masks { get; set; } = [];
    public Dictionary<string, string> DiffuseMasks { get; set; } = [];
    public Dictionary<string, Dictionary<string,string>> PaletteImages { get; set; } = [];
    public Dictionary<string,string> CustomMasks { get; set; } = [];
    public Dictionary<string,Dictionary<string,string>> PresetMasks { get; set; } = [];
    public string[] ColorChannels { get; set; } = ["Colour"];
    public string[] CustomDefaults { get; set; } = [];
    public string Author { get; set; } = "";
    public string Website { get; set; } = "";
    public Dictionary<string, Dictionary<string, string>> TextureOptions { get; set; } = [];

    internal string[] ColorChoices => Colors.Keys.Concat(TextureOptions.Keys).Distinct().Concat(Method == OverlayMethod.Shader ? new[] { "Custom" } : []).ToArray();
    internal bool UsesShader(OverlayChoice choice) => Method == OverlayMethod.Shader && !TextureOptions.ContainsKey(choice.Color);
    internal OverlayChoice NewChoice()=>new(){Color=ColorChoices.First(),Custom=CustomDefaults.FirstOrDefault()??"#956556",CustomColors=CustomDefaults.Skip(1).ToList()};
    internal string CustomColor(OverlayChoice choice,int index) => index==0?choice.Custom:choice.CustomColors.ElementAtOrDefault(index-1)??choice.Custom;
    internal void SetCustomColor(OverlayChoice choice,int index,string value)
    {
        if(index==0){choice.Custom=value;return;}
        while(choice.CustomColors.Count<index)choice.CustomColors.Add(choice.Custom);
        choice.CustomColors[index-1]=value;
    }
    internal Vector4 ResolveColor(OverlayChoice choice)
    {
        if (Method != OverlayMethod.Shader && choice.Color == "Custom")
            throw new InvalidDataException(Name + " does not support custom colours.");
        string value = choice.Color == "Custom" && Method == OverlayMethod.Shader ? choice.Custom
            : Colors.TryGetValue(choice.Color, out var preset) ? preset
            : throw new InvalidDataException("Unknown colour for " + Name + ": " + choice.Color);
        if (value == "Hair") return new(0, 0, 0, 1);
        if (value == "Highlights") return new(0, 0, 0, 2);
        if (value.Length != 7 || value[0] != '#' || !uint.TryParse(value.AsSpan(1), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out uint rgb))
            throw new InvalidDataException("Invalid overlay colour: " + value);
        float Linear(uint channel) { float c = channel / 255f; return c <= .04045f ? c / 12.92f : MathF.Pow((c + .055f) / 1.055f, 2.4f); }
        return new(Linear((rgb >> 16) & 255), Linear((rgb >> 8) & 255), Linear(rgb & 255), 0);
    }
}

internal static class AppearanceTarget
{
    internal static bool Includes(IReadOnlyCollection<Guid>? targets,Guid collection)=>collection!=Guid.Empty&&targets?.Contains(collection)==true;
    internal static bool Migrate(MiqoteOptions options,IEnumerable<Guid> known,Guid source)
    {
        var ids=known.Where(id=>id!=Guid.Empty).Distinct().Order().ToArray();bool changed=false;
        List<Guid>? Targets(AppearanceScope legacy)=>legacy switch
        {AppearanceScope.Off=>[],AppearanceScope.Everyone=>[..ids],AppearanceScope.Self when ids.Contains(source)=>[source],_=>null};
        if(options.TailCollections==null&&Targets(options.Tails) is {} tails){options.TailCollections=tails;changed=true;}
        if(options.EarCollections==null&&Targets(options.Ears) is {} ears){options.EarCollections=ears;changed=true;}
        return changed;
    }
}
