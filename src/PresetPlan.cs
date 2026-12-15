
namespace Aetherform;

internal static class PresetPlan
{
    internal static bool SameMap<TKey,T>(Dictionary<TKey,T> left,Dictionary<TKey,T> right,Func<T,T,bool> equal) where TKey:notnull
    {
        if(left.Count!=right.Count)return false;
        foreach(var (key,value) in left)
            if(!right.TryGetValue(key,out var other)||!equal(value,other))return false;
        return true;
    }
    internal static bool SameBody(AetherPreset a,AetherPreset b)=>
        SameMap(a.Shapes,b.Shapes,static (x,y)=>x==y)&&
        SameMap(a.Body,b.Body,static (x,y)=>x.SequenceEqual(y))&&
        a.Nails.Finger1==b.Nails.Finger1&&a.Nails.Finger2==b.Nails.Finger2&&
        a.Nails.Toe1==b.Nails.Toe1&&a.Nails.Toe2==b.Nails.Toe2&&
        a.Customise?.Schema==b.Customise?.Schema&&a.Customise?.Name==b.Customise?.Name&&a.Customise?.SourceId==b.Customise?.SourceId&&
        (a.Customise==null||SameMap(a.Customise.Bones,b.Customise!.Bones,static (x,y)=>
            x.Translation==y.Translation&&x.Rotation==y.Rotation&&x.Scaling==y.Scaling&&x.ChildScaling==y.ChildScaling&&
            x.PropagateScale==y.PropagateScale&&x.PropagateRotation==y.PropagateRotation&&
            x.PropagateTranslation==y.PropagateTranslation&&x.ChildScalingIndependent==y.ChildScalingIndependent));
    internal static bool Same(AetherPreset a,AetherPreset b)=>
        a.Id==b.Id&&a.Name==b.Name&&a.Refits==b.Refits&&a.LibraryRefits==b.LibraryRefits&&a.HighlightTips==b.HighlightTips&&
        a.Physics.AsSpan().SequenceEqual(b.Physics)&&a.OverlayOrder.SequenceEqual(b.OverlayOrder)&&
        SameMap(a.Overlays,b.Overlays,static (x,y)=>x.Enabled==y.Enabled&&x.Color==y.Color&&x.Custom==y.Custom&&x.CustomColors.SequenceEqual(y.CustomColors))&&
        SameMap(a.Integrations,b.Integrations,static (x,y)=>x.Enabled==y.Enabled&&x.Managed==y.Managed&&x.Choice==y.Choice&&x.ModIdentity==y.ModIdentity)&&SameBody(a,b);
    internal static bool BodyChanged(PresetBook before,PresetBook after)=>!SameMap(before.Items,after.Items,SameBody);
    internal static int Changes(PresetBook saved,PresetBook draft)
    {
        int count=saved.RefitPriority==draft.RefitPriority?0:1;
        var a=saved.Miqote;var b=draft.Miqote;
        static bool Targets(List<Guid>? x,List<Guid>? y)=>x==null?y==null:y!=null&&x.SequenceEqual(y);
        if(a.Tails!=b.Tails||a.Ears!=b.Ears||a.ReplacementEars!=b.ReplacementEars||a.HighlightTips!=b.HighlightTips||
            !Targets(a.TailCollections,b.TailCollections)||!Targets(a.EarCollections,b.EarCollections))count++;
        foreach(var (id,item) in saved.Items)
            if(!draft.Items.TryGetValue(id,out var next)||!Same(item,next))count++;
        foreach(var id in draft.Items.Keys)if(!saved.Items.ContainsKey(id))count++;
        foreach(var (id,target) in saved.Assignments)if(draft.Assignments.GetValueOrDefault(id)!=target)count++;
        foreach(var (id,target) in draft.Assignments)if(target.HasValue&&!saved.Assignments.ContainsKey(id))count++;
        return count;
    }
    internal static Guid[] Affected(PresetBook before,PresetBook after,IEnumerable<Guid> collections)=>
        before.Assignments.Keys.Union(after.Assignments.Keys).Intersect(collections).Where(id=>
            before.Assignments.GetValueOrDefault(id)!=after.Assignments.GetValueOrDefault(id)||
            after.Assignments.GetValueOrDefault(id) is {} target&&(!before.Items.TryGetValue(target,out var old)||!Same(old,after.Items[target]))).ToArray();
}
