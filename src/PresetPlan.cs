using System.Text.Json;

namespace Aetherform;

internal static class PresetPlan
{
    internal static bool BodyChanged(PresetBook before,PresetBook after)=>
        !before.Items.Keys.Order().SequenceEqual(after.Items.Keys.Order()) || after.Items.Values.Any(p=>
            !before.Items.TryGetValue(p.Id,out var old)||JsonSerializer.Serialize(old.Shapes)!=JsonSerializer.Serialize(p.Shapes)||JsonSerializer.Serialize(old.Body)!=JsonSerializer.Serialize(p.Body)||JsonSerializer.Serialize(old.Nails)!=JsonSerializer.Serialize(p.Nails)||old.Customise?.Revision!=p.Customise?.Revision);
    internal static Guid[] Affected(PresetBook before,PresetBook after,IEnumerable<Guid> collections)=>
        before.Assignments.Keys.Union(after.Assignments.Keys).Intersect(collections).Where(id=>
            before.Assignments.GetValueOrDefault(id)!=after.Assignments.GetValueOrDefault(id)||
            after.Assignments.GetValueOrDefault(id) is {} target&&(!before.Items.TryGetValue(target,out var old)||old.Revision!=after.Items[target].Revision)).ToArray();
}
