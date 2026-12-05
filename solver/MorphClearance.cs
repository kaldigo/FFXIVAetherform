using System.Numerics;
using Proteus.Services;

namespace Aetherform.Geometry;

// A displacement field transports positions, but not the distance to the body.
// Retain authored exterior clearance against the selected (modified) AF body.
internal sealed class MorphClearance
{
    private sealed class Surface
    {
        internal readonly ClearanceSurface Tree;
        private readonly Dictionary<Vector3,Vector3> normals=[];
        internal Surface(Vector3[] corners)
        {
            Tree=new(corners);
            for(int i=0;i<corners.Length;i+=3)
            {
                var n=Vector3.Cross(corners[i+1]-corners[i],corners[i+2]-corners[i]);
                if(n.LengthSquared()<1e-16f) continue;
                n=Vector3.Normalize(n);
                for(int j=0;j<3;j++) normals[corners[i+j]]=normals.GetValueOrDefault(corners[i+j])+n;
            }
        }
        internal (Vector3 Point,Vector3 Normal,float Gap) Sample(Vector3 p)
        {
            var hit=Tree.Nearest(p);int t=3*hit.Face;var c=Tree.Points;
            BrushTransfer.ClosestOnTriangle(p,c[t],c[t+1],c[t+2],out float a,out float b,out float d);
            Vector3 N(Vector3 v)=>normals[v].LengthSquared()>1e-12f?Vector3.Normalize(normals[v]):hit.Normal;
            var n=a*N(c[t])+b*N(c[t+1])+d*N(c[t+2]);
            n=n.LengthSquared()>1e-12f?Vector3.Normalize(n):hit.Normal;
            return(hit.Point,n,Vector3.Dot(p-hit.Point,n));
        }
    }
    private readonly Surface source,target;
    internal MorphClearance(Vector3[] rest,Vector3[] fitted){source=new(rest);target=new(fitted);}

    internal Vector3 Preserve(Vector3 rest,Vector3 fitted)
    {
        var old=source.Sample(rest);
        // An authored contact, inset or hidden interior is not an exterior gap.
        // In particular this must not project all garment skin onto the AF body.
        if(old.Gap<=.001f) return fitted;
        for(int pass=0;pass<8;pass++)
        {
            var hit=target.Sample(fitted);float loss=old.Gap-hit.Gap;
            if(loss<=.001f) break;
            fitted+=loss*hit.Normal;
        }
        return fitted;
    }
}
