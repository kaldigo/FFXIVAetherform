using System.Numerics;

namespace Aetherform.Geometry;

// A linear skinning coefficient contains both mass and its rest-position moment.
// Keeping these separate also works on barycentric samples of a skinned triangle.
internal static class MotionWeights
{
    internal readonly record struct Coefficient(double Mass, Vector3 Moment);

    internal static Dictionary<string,float> FitSkin(Vector3 fitted,IReadOnlyDictionary<string,float> authored,
        IReadOnlyDictionary<string,Coefficient> target,IReadOnlySet<string> bodyBones,int capacity,float blend)
    {
        var desired=authored.Where(p=>!bodyBones.Contains(p.Key)&&p.Value>1e-10).ToDictionary();
        double bodyMass=1-desired.Values.Sum(v=>(double)v),total=target.Values.Sum(c=>c.Mass);
        if(total<=0)throw new InvalidDataException("Missing target skin weights");
        foreach(var (bone,c) in target)if(c.Mass>0)desired[bone]=(float)(bodyMass*c.Mass/total);
        var mixed=authored.Keys.Union(desired.Keys).ToDictionary(n=>n,n=>(1-blend)*authored.GetValueOrDefault(n)+blend*desired.GetValueOrDefault(n));
        // Skin follows the selected body's fine weight field. Its rest offset
        // remains in geometry; do not carry a coarse vanilla body-weight error
        // into the newly exposed skin. Garment-owned mass remains separate.
        var empty=new Dictionary<string,Coefficient>();
        return FitFinal(fitted,fitted,mixed,empty,empty,bodyBones,capacity,0);
    }

    internal static Dictionary<string,float> FitFinal(Vector3 rest,Vector3 fitted,
        IReadOnlyDictionary<string,float> authored,IReadOnlyDictionary<string,Coefficient> oldBody,
        IReadOnlyDictionary<string,Coefficient> newBody,IReadOnlySet<string> bodyBones,int capacity,float blend)
    {
        if(!float.IsFinite(blend)||blend<0||blend>1)throw new InvalidDataException("Invalid movement conversion mask");
        // A new point can interpolate more garment bones than its four-weight
        // shader can read. Keep the strongest garment influences and their
        // total mass, reserving a body slot when the source has body motion.
        // Original native vertices already fit their format and stay exact.
        var owned=authored.Where(p=>!bodyBones.Contains(p.Key)&&p.Value>0).OrderByDescending(p=>p.Value).ThenBy(p=>p.Key,StringComparer.Ordinal).ToArray();
        double bodyMass=authored.Where(p=>bodyBones.Contains(p.Key)).Sum(p=>(double)p.Value);
        int ownedLimit=capacity-(bodyMass>1e-8?1:0);
        if(owned.Length>ownedLimit)
        {
            var kept=owned.Take(ownedLimit).ToArray();double scale=owned.Sum(p=>(double)p.Value)/kept.Sum(p=>(double)p.Value);
            var reduced=authored.Where(p=>bodyBones.Contains(p.Key)).ToDictionary();
            foreach(var (name,mass) in kept)reduced[name]=(float)(mass*scale);
            authored=reduced;
        }
        var empty=new Dictionary<string,Coefficient>();
        if(blend==0)return Fit(rest,rest,authored,empty,empty,bodyBones,capacity,25);
        var result=Fit(rest,fitted,authored,oldBody,newBody,bodyBones,capacity,25);
        if(blend==1)return result;
        var mixed=authored.Keys.Union(result.Keys).ToDictionary(n=>n,n=>(1-blend)*authored.GetValueOrDefault(n)+blend*result.GetValueOrDefault(n));
        return Fit(fitted,fitted,mixed,empty,empty,bodyBones,capacity,25);
    }

    internal static Dictionary<string,float> Fit(Vector3 source, Vector3 target,
        IReadOnlyDictionary<string,float> authored,
        IReadOnlyDictionary<string,Coefficient> oldBody,
        IReadOnlyDictionary<string,Coefficient> newBody,
        IReadOnlySet<string> bodyBones, int capacity, double translationScaleMm)
    {
        if (!(translationScaleMm > 0) || !double.IsFinite(translationScaleMm))
            throw new ArgumentOutOfRangeException(nameof(translationScaleMm));
        authored=authored.Where(p=>p.Value>1e-10).ToDictionary();
        var names=authored.Keys.Union(oldBody.Keys).Union(newBody.Keys).Order(StringComparer.Ordinal).ToArray();
        Vector3 BodyPosition(IReadOnlyDictionary<string,Coefficient> body) => body.Values.Aggregate(Vector3.Zero,(p,c)=>p+c.Moment);
        var residual=target-source-(BodyPosition(newBody)-BodyPosition(oldBody));
        var displacement=target-source;
        double scale2=translationScaleMm*translationScaleMm;
        double diagonal=scale2+displacement.LengthSquared();
        var desired=new Dictionary<string,Coefficient>();
        foreach (string name in names)
        {
            double weight=authored.GetValueOrDefault(name);
            var a=oldBody.GetValueOrDefault(name);var b=newBody.GetValueOrDefault(name);
            // Recenter all moments at the original garment vertex. The added
            // residual makes the target coefficients sum to the emitted position.
            desired[name]=new(weight+b.Mass-a.Mass,
                b.Moment-a.Moment-(float)(b.Mass-a.Mass)*source+(float)weight*residual);
        }
        double Preferred(string name)
        {
            var c=desired[name];
            return (scale2*c.Mass+Vector3.Dot(displacement,c.Moment))/diagonal;
        }
        // Bones absent from the source body belong to the garment's own rig.
        var locked=authored.Where(p=>p.Value>1e-10&&!bodyBones.Contains(p.Key)).ToDictionary();
        if(locked.Count>capacity)throw new InvalidDataException("Garment-owned influences exceed the output format");
        int available=capacity-locked.Count;
        double mass=1-locked.Values.Sum(v=>(double)v);
        if (available<=0 || mass<=1e-8) return authored.ToDictionary();
        var active=names.Where(n=>!locked.ContainsKey(n)).OrderByDescending(Preferred)
            .ThenBy(n=>n,StringComparer.Ordinal).Take(available).ToArray();
        if(active.Length==0) return authored.ToDictionary();
        // Exact projection onto a simplex. Every active diagonal is the same.
        var preferred=active.Select(Preferred).ToArray();
        double low=preferred.Min()-mass, high=preferred.Max();
        for(int iteration=0;iteration<64;iteration++)
        {
            double threshold=(low+high)/2;
            if(preferred.Sum(v=>Math.Max(0,v-threshold))>mass) low=threshold;
            else high=threshold;
        }
        var candidate=locked.ToDictionary();
        for(int i=0;i<active.Length;i++)
        {
            float value=(float)Math.Max(0,preferred[i]-high);
            if(value>0) candidate[active[i]]=value;
        }
        // Compare the actual byte-weight result. Locked garment influences keep
        // their original byte masses even when body influences need rounding.
        var free=candidate.Keys.Where(n=>!locked.ContainsKey(n)).ToArray();
        var packed=free.Select(n=>(int)Math.Floor(255d*candidate[n])).ToArray();
        int remaining=255-locked.Values.Sum(v=>(int)Math.Round(255d*v))-packed.Sum();
        foreach(int i in Enumerable.Range(0,free.Length)
            .OrderByDescending(i=>255d*candidate[free[i]]-packed[i]).ThenBy(i=>free[i],StringComparer.Ordinal).Take(remaining))
            packed[i]++;
        for(int i=0;i<free.Length;i++) candidate[free[i]]=packed[i]/255f;
        candidate=candidate.Where(p=>p.Value>0).ToDictionary();
        double Error(IReadOnlyDictionary<string,float> weights)
        {
            double error=0;
            foreach(string name in names)
            {
                double w=weights.GetValueOrDefault(name);var c=desired[name];
                error+=scale2*(w-c.Mass)*(w-c.Mass)+((float)w*displacement-c.Moment).LengthSquared();
            }
            return error;
        }
        return authored.Count>capacity || Error(candidate)<Error(authored)-1e-9 ? candidate : authored.ToDictionary();
    }
}
