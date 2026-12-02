using System.IO.Compression;
using System.Numerics;
using System.Text.Json;
using Proteus.Services;

namespace Aetherform.Geometry;

// Sparse changes on an exact finished MDL. No topology, UV or skinning edits.
public sealed class CustomFitMorph
{
    public int Schema { get; init; }
    public string BaseSha256 { get; init; } = "";
    public Vertex[] Vertices { get; init; } = [];
    public sealed class Vertex
    {
        public int Mesh { get; init; }
        public int Index { get; init; }
        public float[] DeltaMm { get; init; } = [];
        public float[] Rotation { get; init; } = [];
    }

    public static byte[] Apply(byte[] source,byte[] compressed)
    {
        const int maximum=32*1024*1024;
        if(compressed.Length>maximum) throw new InvalidDataException("Custom morph is too large.");
        using var input=new GZipStream(new MemoryStream(compressed,false),CompressionMode.Decompress);
        using var decoded=new MemoryStream();
        var buffer=new byte[65536];int count;
        while((count=input.Read(buffer))!=0)
        {
            if(decoded.Length+count>maximum) throw new InvalidDataException("Custom morph is too large.");
            decoded.Write(buffer,0,count);
        }
        CustomFitMorph morph;
        try { morph=JsonSerializer.Deserialize<CustomFitMorph>(decoded.ToArray()) ?? throw new InvalidDataException("Empty custom morph."); }
        catch(JsonException ex) { throw new InvalidDataException("Invalid custom morph.",ex); }
        if(morph.Schema!=1 || morph.BaseSha256!=CustomFitRecipe.Hash(source) || morph.Vertices==null || morph.Vertices.Length>262144)
            throw new InvalidDataException("Custom morph does not match this base model.");
        var result=(byte[])source.Clone();var layout=SecondSkinWriter.Parse(result);
        var seen=new HashSet<(int,int)>();
        foreach(var v in morph.Vertices)
        {
            if(v==null || v.Mesh<layout.Lod0MeshIndex || v.Mesh>=layout.Lod0MeshIndex+layout.Lod0MeshCount ||
                v.Index<0 || v.Index>=BitConverter.ToUInt16(result,layout.MeshStart+36*v.Mesh) ||
                v.DeltaMm==null || v.DeltaMm.Length!=3 || v.DeltaMm.Any(x=>!float.IsFinite(x)) ||
                v.Rotation==null || v.Rotation.Length!=4 || v.Rotation.Any(x=>!float.IsFinite(x)) ||
                !seen.Add((v.Mesh,v.Index))) throw new InvalidDataException("Invalid custom morph vertex.");
            var rotation=new Quaternion(v.Rotation[0],v.Rotation[1],v.Rotation[2],v.Rotation[3]);
            if(Math.Abs(rotation.LengthSquared()-1)>0.001f) throw new InvalidDataException("Invalid custom morph rotation.");
            rotation=Quaternion.Normalize(rotation);
            int header=layout.MeshStart+36*v.Mesh;
            int At(SecondSkinWriter.VElem e)=>layout.Vb+BitConverter.ToInt32(result,header+20+4*e.Stream)+v.Index*result[header+32+e.Stream]+e.Offset;
            var values=new float[4];
            foreach(var e in layout.Decls[v.Mesh].Where(e=>e.Usage is 0 or 3 or 5 or 6))
            {
                int at=At(e);SecondSkinWriter.ReadTyped(result,at,e.Type,values);
                var p=new Vector3(values[0],values[1],values[2]);
                if(e.Usage==0)
                {
                    p+=new Vector3(v.DeltaMm[0],v.DeltaMm[1],v.DeltaMm[2])/1000;
                    if(!float.IsFinite(p.X)||!float.IsFinite(p.Y)||!float.IsFinite(p.Z)) throw new InvalidDataException("Nonfinite morph position.");
                    SecondSkinWriter.WriteXYZ(result,at,e.Type,p.X,p.Y,p.Z);
                }
                else
                {
                    if(e.Type==8) p=2*p-Vector3.One;
                    if(p.LengthSquared()<1e-10f)continue;
                    p=Vector3.Transform(Vector3.Normalize(p),rotation);
                    SecondSkinWriter.WriteNormal(result,at,e.Type,p.X,p.Y,p.Z);
                }
            }
        }
        // Include equipment-shape replacement vertices in conservative bounds.
        var min=new Vector3(float.PositiveInfinity);var max=new Vector3(float.NegativeInfinity);float radius=layout.Radius;
        for(int m=layout.Lod0MeshIndex;m<layout.Lod0MeshIndex+layout.Lod0MeshCount;m++)
            foreach(var mm in new GarmentClearance.Mesh(layout,m).P)
            {
                var p=mm/1000;min=Vector3.Min(min,p);max=Vector3.Max(max,p);radius=Math.Max(radius,p.Length());
            }
        BitConverter.TryWriteBytes(result.AsSpan(layout.Mh,4),radius);
        foreach(var (start,n) in new[]{(layout.ModelBBoxAt,4),(layout.BoneBBoxAt,(int)layout.BoneCount)})
            for(int box=0;box<n;box++)for(int axis=0;axis<3;axis++)
            {
                int at=start+32*box+4*axis;
                BitConverter.TryWriteBytes(result.AsSpan(at,4),Math.Min(BitConverter.ToSingle(result,at),min[axis]));
                BitConverter.TryWriteBytes(result.AsSpan(at+16,4),Math.Max(BitConverter.ToSingle(result,at+16),max[axis]));
            }
        return result;
    }
}
