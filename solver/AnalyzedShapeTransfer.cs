using System.Numerics;

namespace Aetherform.Geometry;

// Extend the analyzed base-surface deformation to authored shape replacements.
// Shape occurrences retain their source triangle and share one target per vertex.
internal static class AnalyzedShapeTransfer
{
    internal static Vector3 Map(Vector3 point,Vector3[] rest,Vector3[] fitted)
    {
        var e=rest[1]-rest[0];var f=rest[2]-rest[0];var d=point-rest[0];
        var u=fitted[1]-fitted[0];var v=fitted[2]-fitted[0];
        var n=Vector3.Cross(e,f);var m=Vector3.Cross(u,v);
        double ee=Vector3.Dot(e,e),ef=Vector3.Dot(e,f),ff=Vector3.Dot(f,f),det=ee*ff-ef*ef;
        if(det>1e-12*ee*ff && n.LengthSquared()>1e-16f && m.LengthSquared()>1e-16f)
        {
            double de=Vector3.Dot(d,e),df=Vector3.Dot(d,f);
            float a=(float)((de*ff-df*ef)/det),b=(float)((df*ee-de*ef)/det);
            float height=Vector3.Dot(d,Vector3.Normalize(n));
            float scale=MathF.Sqrt(m.Length()/n.Length());
            return fitted[0]+a*u+b*v+height*scale*Vector3.Normalize(m);
        }
        // A collapsed source triangle has no surface frame. Its longest edge
        // still defines a measured rotation/scale; a point defines translation.
        int longest=0;float length=0;
        for(int i=0;i<3;i++)
        {
            float q=Vector3.DistanceSquared(rest[i],rest[(i+1)%3]);
            if(q>length){length=q;longest=i;}
        }
        if(length<1e-16f)return fitted[0]+d;
        int next=(longest+1)%3;var oldEdge=rest[next]-rest[longest];var newEdge=fitted[next]-fitted[longest];
        float ratio=newEdge.Length()/oldEdge.Length();
        if(ratio<1e-8f)return fitted[longest];
        var oldDirection=Vector3.Normalize(oldEdge);var newDirection=Vector3.Normalize(newEdge);
        float dot=Math.Clamp(Vector3.Dot(oldDirection,newDirection),-1,1);Quaternion rotation;
        if(dot<-.999999f)
        {
            var axis=Vector3.Cross(oldDirection,MathF.Abs(oldDirection.X)<.8f?Vector3.UnitX:Vector3.UnitY);
            rotation=Quaternion.CreateFromAxisAngle(Vector3.Normalize(axis),MathF.PI);
        }
        else rotation=Quaternion.Normalize(new Quaternion(Vector3.Cross(oldDirection,newDirection),1+dot));
        return fitted[longest]+ratio*Vector3.Transform(point-rest[longest],rotation);
    }

    internal static int Fill(Vector3[] rest,int[] indices,double[]?[] fitted,(int Occurrence,int Replacement)[] replacements)
    {
        var sums=new Dictionary<int,(double X,double Y,double Z,double Weight)>();
        foreach(var (occurrence,replacement) in replacements.Distinct())
        {
            if(occurrence<0||occurrence>=indices.Length||replacement<0||replacement>=rest.Length)
                throw new InvalidDataException("Shape replacement exceeds its source draw");
            if(fitted[replacement]!=null)continue;
            int face=occurrence/3;var ids=indices.AsSpan(3*face,3).ToArray();
            if(ids.Any(i=>fitted[i]==null))throw new InvalidDataException("Shape source triangle lacks analyzed deformation");
            var source=ids.Select(i=>rest[i]).ToArray();
            var target=ids.Select(i=>new Vector3((float)fitted[i]![0],(float)fitted[i]![1],(float)fitted[i]![2])).ToArray();
            var p=Map(rest[replacement],source,target);
            if(!float.IsFinite(p.X)||!float.IsFinite(p.Y)||!float.IsFinite(p.Z))throw new InvalidDataException("Nonfinite analyzed shape position");
            double weight=Math.Max(1e-12,Vector3.Cross(source[1]-source[0],source[2]-source[0]).Length());
            var old=sums.GetValueOrDefault(replacement);sums[replacement]=(old.X+weight*p.X,old.Y+weight*p.Y,old.Z+weight*p.Z,old.Weight+weight);
        }
        foreach(var (vertex,value) in sums)
        {
            fitted[vertex]=[value.X/value.Weight,value.Y/value.Weight,value.Z/value.Weight];
        }
        if(replacements.Any(r=>fitted[r.Replacement]==null))throw new InvalidDataException("An authored shape lacks analyzed deformation");
        return sums.Count;
    }
}
