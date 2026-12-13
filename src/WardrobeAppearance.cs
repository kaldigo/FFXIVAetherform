namespace Aetherform;

// Native wardrobe keys are additive to V1. Global scopes deliberately have no
// representation here: reading or projecting a preset must never change them.
internal static class WardrobeAppearance
{
    internal static MiqoteOptions GlobalUpdate(MiqoteOptions current,string expected,IReadOnlyDictionary<string,string> values,IEnumerable<Guid> collections)
    {
        if(expected!=System.Text.Json.JsonSerializer.Serialize(current))throw new InvalidDataException("Appearance settings changed in Aetherform. Discard and reload before applying.");
        if(values.Keys.Any(k=>k is not ("Tails" or "Ears" or "ReplacementEars")))throw new InvalidDataException("Unsupported global appearance setting.");
        var known=collections.Where(id=>id!=Guid.Empty).ToHashSet();
        List<Guid> Targets(string key,List<Guid>? previous)
        {
            Guid[] ids;
            try{ids=System.Text.Json.JsonSerializer.Deserialize<Guid[]>(values.GetValueOrDefault(key)??"[]")??throw new InvalidDataException("Missing collection selection.");}
            catch(System.Text.Json.JsonException){throw new InvalidDataException("Update Aetherloom to select appearance collections.");}
            if(ids.Length>1024||ids.Contains(Guid.Empty)||ids.Distinct().Count()!=ids.Length||ids.Any(id=>!known.Contains(id)&&previous?.Contains(id)!=true))
                throw new InvalidDataException("A selected appearance collection is unavailable or duplicated.");
            return ids.Order().ToList();
        }
        if(values.GetValueOrDefault("ReplacementEars") is not ("true" or "false"))throw new InvalidDataException("Invalid ear appearance.");
        return new(){Tails=current.Tails,Ears=current.Ears,TailCollections=Targets("Tails",current.TailCollections),EarCollections=Targets("Ears",current.EarCollections),ReplacementEars=values["ReplacementEars"]=="true",HighlightTips=current.HighlightTips};
    }
    internal const string Prefix = "appearance:";
    internal const string Tips = "appearance:ear-tips";
    internal const string Order = "appearance:overlay-order";
    internal static bool HasChoices(IReadOnlyDictionary<string,string> state) => state.Keys.Any(k => k.StartsWith(Prefix,StringComparison.Ordinal));
    internal static bool RequiresBody(IReadOnlyDictionary<string,string> state) => state.Keys.Any(k=>k!="$race"&&k!="$gender"&&k!="$clan"&&!k.StartsWith(Prefix,StringComparison.Ordinal)&&!k.StartsWith("integration:aetherform.integration.",StringComparison.Ordinal));
    internal static void Apply(AetherPreset preset, IReadOnlyDictionary<string,string> state, IEnumerable<OverlayDefinition> definitions)
    {
        var catalogue=definitions.ToArray();
        string[]? order=null;
        if(state.TryGetValue(Order,out var encoded))
        {
            try{order=System.Text.Json.JsonSerializer.Deserialize<string[]>(encoded)??throw new InvalidDataException("Missing overlay list.");}
            catch(System.Text.Json.JsonException){throw new InvalidDataException("Invalid overlay list.");}
            if(order.Any(string.IsNullOrWhiteSpace)||order.Distinct().Count()!=order.Length)throw new InvalidDataException("An overlay is listed more than once or has no design.");
            if(order.Any(id=>!catalogue.Any(d=>d.Id==id)))throw new InvalidDataException("A selected overlay is not available in this Aetherform version.");
            // An explicit list replaces the inherited list, including when empty.
            foreach(var choice in preset.Overlays.Values)choice.Enabled=false;
            preset.OverlayOrder=[..order];
            foreach(string id in order)
            {
                if(!preset.Overlays.TryGetValue(id,out var choice))preset.Overlays[id]=choice=catalogue.Single(d=>d.Id==id).NewChoice();
                choice.Enabled=true;
            }
        }
        foreach(var definition in catalogue)
        {
            string prefix=Prefix+"overlay:"+definition.Id+":";
            if(!state.Keys.Any(k=>k.StartsWith(prefix,StringComparison.Ordinal)))continue;
            var choice=preset.Overlays.GetValueOrDefault(definition.Id)??definition.NewChoice();
            if(state.TryGetValue(prefix+"enabled",out var enabled))choice.Enabled=enabled switch{"true"=>true,"false"=>false,_=>throw new InvalidDataException("Invalid overlay toggle.")};
            if(state.TryGetValue(prefix+"color",out var color))
            {
                if(!definition.ColorChoices.Contains(color))throw new InvalidDataException("Unknown colour for "+definition.Name+".");
                choice.Color=color;
            }
            if(state.TryGetValue(prefix+"custom",out var custom))choice.Custom=custom;
            for(int i=1;i<definition.ColorChannels.Length;i++)
                if(state.TryGetValue(prefix+"custom:"+i,out var extra))definition.SetCustomColor(choice,i,extra);
            if(choice.Enabled&&definition.UsesShader(choice))
            {
                definition.ResolveColor(choice);
                if(choice.Color=="Custom")for(int i=1;i<definition.ColorChannels.Length;i++)definition.ResolveColor(new(){Color="Custom",Custom=definition.CustomColor(choice,i)});
            }
            preset.Overlays[definition.Id]=choice;
            if(order!=null&&!order.Contains(definition.Id))choice.Enabled=false;
        }
        if(state.TryGetValue(Tips,out var tips))preset.HighlightTips=tips switch{"Off"=>false,"Highlights"=>true,_=>throw new InvalidDataException("Unknown ear-tip colour.")};
        var known=catalogue.SelectMany(d=>new[]{Prefix+"overlay:"+d.Id+":enabled",Prefix+"overlay:"+d.Id+":color",Prefix+"overlay:"+d.Id+":custom"}
            .Concat(Enumerable.Range(1,Math.Max(0,d.ColorChannels.Length-1)).Select(i=>Prefix+"overlay:"+d.Id+":custom:"+i))).Append(Tips).Append(Order).ToHashSet();
        bool Retained(string key)=>order!=null&&key.StartsWith(Prefix+"overlay:",StringComparison.Ordinal)&&!order.Any(id=>key.StartsWith(Prefix+"overlay:"+id+":",StringComparison.Ordinal));
        if(state.Keys.Any(k=>k.StartsWith(Prefix,StringComparison.Ordinal)&&!known.Contains(k)&&!Retained(k)))throw new InvalidDataException("This version of Aetherform does not support a saved appearance option.");
        OverlayList.Validate(preset);
    }
}
