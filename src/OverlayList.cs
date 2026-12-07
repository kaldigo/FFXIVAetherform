namespace Aetherform;

// The legacy dictionary keeps saved choices and wardrobe V1 keys compatible.
// Order represents only the user's selected rows, not the available catalogue.
internal static class OverlayList
{
    private const string Pending="$new:";
    internal static string[] Rows(AetherPreset preset)=>preset.OverlayOrder.Where(id=>IsPending(id)||preset.Overlays.GetValueOrDefault(id)?.Enabled==true)
        .Concat(preset.Overlays.Where(p=>p.Value.Enabled).Select(p=>p.Key)).Distinct().ToArray();
    internal static bool IsPending(string key)=>key.StartsWith(Pending,StringComparison.Ordinal);
    internal static void Add(AetherPreset preset)=>preset.OverlayOrder=[..Rows(preset),Pending+Guid.NewGuid().ToString("N")];
    internal static void Select(AetherPreset preset,string row,OverlayDefinition definition)
    {
        var rows=Rows(preset).ToList();int index=rows.IndexOf(row);
        if(index<0)throw new InvalidDataException("Overlay row is no longer available.");
        if(row!=definition.Id&&rows.Contains(definition.Id))throw new InvalidDataException("This overlay is already in the list.");
        if(preset.Overlays.TryGetValue(row,out var old))old.Enabled=false;
        if(!preset.Overlays.TryGetValue(definition.Id,out var choice))preset.Overlays[definition.Id]=choice=definition.NewChoice();
        choice.Enabled=true;rows[index]=definition.Id;preset.OverlayOrder=rows;
    }
    internal static void Remove(AetherPreset preset,string row)
    {
        preset.OverlayOrder=Rows(preset).Where(id=>id!=row).ToList();
        if(preset.Overlays.TryGetValue(row,out var choice))choice.Enabled=false;
    }
    internal static void Move(AetherPreset preset,string row,int delta)
    {
        var rows=Rows(preset).ToList();int index=rows.IndexOf(row),next=index+delta;
        if(index<0||next<0||next>=rows.Count)return;
        (rows[index],rows[next])=(rows[next],rows[index]);preset.OverlayOrder=rows;
    }
    internal static void Validate(AetherPreset preset)
    {
        if(preset.OverlayOrder.Any(IsPending))throw new InvalidDataException("Select a design for each added overlay, or remove the empty row.");
        if(preset.OverlayOrder.Distinct().Count()!=preset.OverlayOrder.Count)throw new InvalidDataException("An overlay is listed more than once.");
    }
}
