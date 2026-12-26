using Aetherform.Geometry;

namespace Aetherform;

public sealed partial class Plugin
{
    private bool LibraryEnabled(Guid collection)=>body!=null && bodyCatalog!=null &&
        profiles.Presets.Assignments.GetValueOrDefault(collection) is {} id &&
        profiles.Presets.Items.TryGetValue(id,out var preset) && preset.Refits && preset.LibraryRefits;

    private ShapeRefit? LibraryShape(Guid collection,Dictionary<string,string> state)
    {
        var layout=Layout(state);
        if(layout=="")throw new InvalidDataException("Unsupported Aetherform layout.");
        var preset=profiles.Presets.Items[profiles.Presets.Assignments[collection]!.Value].Copy();
        foreach(var (key,value) in state)
            if(key.StartsWith("shape:",StringComparison.Ordinal))preset.Shapes[key]=value;
        ApplyWardrobeMorph(preset,state);
        return SelectedFit(preset,layout,state);
    }
}
