using System.Numerics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Proteus.Services;

namespace Aetherform.Geometry;

// A saved shape instruction. MotionBinding applies its pivot changes separately.
public sealed class BodyGeometryMorph
{
    public int Schema {get;set;}=1;
    public string SourceId {get;set;}="";
    public string Name {get;set;}="";
    public Dictionary<string,BoneEdit> Bones {get;set;}=[];
    [JsonIgnore] public string Revision=>Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(
        "af-geometry-morph-v2|"+ResolverRevision.Value+"|"+RigRevision.Value+"|"+JsonSerializer.Serialize(Bones.OrderBy(p=>p.Key,StringComparer.Ordinal).ToDictionary(p=>p.Key,p=>p.Value)))));
    public sealed record Axis(float X,float Y,float Z)
    {
        [JsonIgnore] public Vector3 Vector=>new(X,Y,Z);
        public static Axis Zero=>new(0,0,0);
        public static Axis One=>new(1,1,1);
    }
    public sealed class BoneEdit
    {
        public Axis Translation {get;set;}=Axis.Zero;
        public Axis Rotation {get;set;}=Axis.Zero;
        public Axis Scaling {get;set;}=Axis.One;
        public Axis ChildScaling {get;set;}=Axis.One;
        public bool PropagateTranslation {get;set;}
        public bool PropagateRotation {get;set;}
        public bool PropagateScale {get;set;}
        public bool ChildScalingIndependent {get;set;}
        [JsonIgnore] public bool Edited=>Translation!=Axis.Zero||Rotation!=Axis.Zero||Scaling!=Axis.One||ChildScalingIndependent&&ChildScaling!=Axis.One;
    }
    public void Validate()
    {
        if(Schema!=1||Bones==null||Bones.Count>2048)throw new InvalidDataException("Invalid Customise+ geometry morph.");
        foreach(var (name,b) in Bones)
        {
            if(string.IsNullOrWhiteSpace(name)||b==null)throw new InvalidDataException("Invalid Customise+ bone.");
            foreach(var v in new[]{b.Translation,b.Rotation,b.Scaling,b.ChildScaling})
                if(v==null||!float.IsFinite(v.X)||!float.IsFinite(v.Y)||!float.IsFinite(v.Z))throw new InvalidDataException("Non-finite Customise+ transform: "+name);
            if(new[]{b.Scaling.X,b.Scaling.Y,b.Scaling.Z,b.ChildScaling.X,b.ChildScaling.Y,b.ChildScaling.Z}.Any(v=>v<=0))
                throw new InvalidDataException("Customise+ geometry requires positive scale values: "+name);
        }
    }
    private sealed class RigData
    {
        public string[] Names {get;set;}=[];
        public int[] Parents {get;set;}=[];
        public float[] Pose {get;set;}=[];
    }
    private static readonly Lazy<RigData> Rig=new(()=>
    {
        using var stream=typeof(BodyGeometryMorph).Assembly.GetManifestResourceStream("Aetherform.geometry-morph-rig.json")??throw new InvalidDataException("Missing AF morph reference rig.");
        return JsonSerializer.Deserialize<RigData>(stream)??throw new InvalidDataException("Invalid AF morph reference rig.");
    });
    // The base game skeleton lacks the secondary joints on refitted skin
    // and clothing. Preserve every parent provided by the actual wearer.
    internal static void SupplyMissingParents(Dictionary<string,string?> parents)
    {
        var rig=Rig.Value;
        for(int i=0;i<rig.Names.Length;i++)
            if(rig.Parents[i]>=0)
                parents.TryAdd(rig.Names[i],rig.Names[rig.Parents[i]]);
    }

    private static readonly Lazy<string> RigRevision=new(()=>
    {
        using var stream=typeof(BodyGeometryMorph).Assembly.GetManifestResourceStream("Aetherform.geometry-morph-rig.json")??throw new InvalidDataException("Missing AF morph reference rig.");
        return Convert.ToHexStringLower(SHA256.HashData(stream));
    });
    internal static Dictionary<string,Vector3> PivotDeltas(IReadOnlyDictionary<string,Matrix4x4> edits)
    {
        var r=Rig.Value;
        var p=MotionBinding.Positions(r.Names,r.Parents,r.Pose);
        return r.Names.Select((name,i)=>(name,i)).ToDictionary(x=>x.name,x=>
            Vector3.Transform(p[x.i],edits[x.name])-p[x.i]);
    }
    public Dictionary<string,Matrix4x4> Matrices()=>Matrices(Rig.Value.Names,Rig.Value.Parents,Rig.Value.Pose);
    // Public array overload permits independent transform and propagation tests.
    public Dictionary<string,Matrix4x4> Matrices(string[] names,int[] parents,float[] pose)
    {
        Validate();int count=names.Length;
        if(parents.Length!=count||pose.Length!=12*count||names.Distinct().Count()!=count)throw new InvalidDataException("Invalid AF morph rig.");
        var rest=new Matrix4x4[count];var current=new Matrix4x4[count];
        for(int i=0;i<count;i++)
        {
            if(parents[i]>=i||parents[i]<-1)throw new InvalidDataException("AF morph rig is not in parent order.");
            int at=12*i;var local=Matrix4x4.CreateScale(pose[at+8],pose[at+9],pose[at+10])*
                Matrix4x4.CreateFromQuaternion(new(pose[at+4],pose[at+5],pose[at+6],pose[at+7]))*
                Matrix4x4.CreateTranslation(pose[at],pose[at+1],pose[at+2]);
            current[i]=rest[i]=parents[i]<0?local:local*rest[parents[i]];
        }
        foreach(string unknown in Bones.Where(p=>p.Value.Edited).Select(p=>p.Key).Except(names))
            throw new InvalidDataException("The AF reference rig has no bone named "+unknown+".");
        for(int i=0;i<count;i++)
        {
            if(!Bones.TryGetValue(names[i],out var edit)||!edit.Edited)continue;
            if(!Matrix4x4.Decompose(current[i],out var scale,out var rotation,out var position))throw new InvalidDataException("Cannot decompose AF bone "+names[i]);
            var e=edit.Rotation.Vector*(MathF.PI/180);
            // Customize+ defines X as yaw, Y as pitch, Z as roll.
            var nextRotation=Quaternion.Normalize(rotation*Quaternion.CreateFromYawPitchRoll(e.X,e.Y,e.Z));
            var nextPosition=position+Vector3.Transform(edit.Translation.Vector,nextRotation);
            var nextScale=scale*edit.Scaling.Vector;
            current[i]=Matrix4x4.CreateScale(nextScale)*Matrix4x4.CreateFromQuaternion(nextRotation)*Matrix4x4.CreateTranslation(nextPosition);
            if(!edit.PropagateTranslation&&!edit.PropagateRotation&&!edit.PropagateScale)continue;
            var deltaRotation=Quaternion.Normalize(nextRotation*Quaternion.Inverse(rotation));
            var childScale=edit.ChildScalingIndependent?edit.ChildScaling.Vector:edit.Scaling.Vector;
            for(int child=i+1;child<count;child++)
            {
                int parent=parents[child];while(parent>=0&&parent!=i)parent=parents[parent];if(parent!=i)continue;
                var matrix=current[child];var offset=matrix.Translation-position;
                if(edit.PropagateScale){matrix*=Matrix4x4.CreateScale(childScale);offset*=childScale;}
                if(edit.PropagateRotation){matrix*=Matrix4x4.CreateFromQuaternion(deltaRotation);offset=Vector3.Transform(offset,deltaRotation);}
                matrix.Translation=position+offset+(edit.PropagateTranslation?nextPosition-position:Vector3.Zero);current[child]=matrix;
            }
        }
        var result=new Dictionary<string,Matrix4x4>(StringComparer.Ordinal);
        for(int i=0;i<count;i++)
        {
            if(current[i]==rest[i]){result[names[i]]=Matrix4x4.Identity;continue;}
            if(!Matrix4x4.Invert(rest[i],out var inverse))throw new InvalidDataException("Singular AF bind matrix.");
            result[names[i]]=inverse*current[i];
        }
        return result;
    }
    public byte[] Apply(byte[] source)=>Apply(source,Matrices());
    public static byte[] Apply(byte[] source,IReadOnlyDictionary<string,Matrix4x4> matrices)
    {
        if(matrices.Values.All(m=>m==Matrix4x4.Identity))return source;
        byte[] result=source.ToArray();var layout=SecondSkinWriter.Parse(source);var components=new float[4];bool changed=false;
        for(int mesh=layout.Lod0MeshIndex;mesh<layout.Lod0MeshIndex+layout.Lod0MeshCount;mesh++)
        {
            int header=layout.MeshStart+36*mesh,count=BitConverter.ToUInt16(source,header);
            int At(SecondSkinWriter.VElem f,int v)=>layout.Vb+BitConverter.ToInt32(source,header+20+4*f.Stream)+v*source[header+32+f.Stream]+f.Offset;
            for(int v=0;v<count;v++)
            {
                var weights=SurfaceSkinning.Read(source,layout,mesh,v);var matrix=new Matrix4x4();bool moved=false;
                foreach(var (bone,w) in weights)
                {
                    if(!matrices.TryGetValue(bone,out var m))throw new InvalidDataException("AF morph rig is missing weighted bone "+bone);
                    moved|=m!=Matrix4x4.Identity;
                    matrix+=m*w;
                }
                if(Math.Abs(weights.Values.Sum()-1)>1e-5f)throw new InvalidDataException("AF body vertex weights are not normalised.");
                if(!moved)continue;
                if(!Matrix4x4.Invert(matrix,out var inverse))throw new InvalidDataException("Customise+ morph collapses an AF vertex.");
                var normalMatrix=Matrix4x4.Transpose(inverse);
                foreach(var field in layout.Decls[mesh].Where(f=>f.Usage is 0 or 3 or 6))
                {
                    int at=At(field,v);SecondSkinWriter.ReadTyped(source,at,field.Type,components);
                    var p=new Vector3(components[0],components[1],components[2]);
                    if(field.Usage==0)
                    {
                        p=Vector3.Transform(p,matrix);SecondSkinWriter.WriteXYZ(result,at,field.Type,p.X,p.Y,p.Z);
                    }
                    else
                    {
                        if(field.Type==8)p=2*p-Vector3.One;
                        p=Vector3.Normalize(Vector3.TransformNormal(p,field.Usage==3?normalMatrix:matrix));
                        SecondSkinWriter.WriteNormal(result,at,field.Type,p.X,p.Y,p.Z);
                    }
                    if(!float.IsFinite(p.X)||!float.IsFinite(p.Y)||!float.IsFinite(p.Z))throw new InvalidDataException("Invalid AF morph vertex.");
                }
                changed=true;
            }
        }
        if(!changed)return source;
        // Expand conservative native bounds without changing topology or skinning.
        var parsed=SecondSkinWriter.Parse(result);var min=new Vector3(float.PositiveInfinity);var max=new Vector3(float.NegativeInfinity);float radius=parsed.Radius;
        for(int m=parsed.Lod0MeshIndex;m<parsed.Lod0MeshIndex+parsed.Lod0MeshCount;m++)foreach(var mm in new GarmentClearance.Mesh(parsed,m).P)
        {var p=mm/1000;min=Vector3.Min(min,p);max=Vector3.Max(max,p);radius=Math.Max(radius,p.Length());}
        BitConverter.TryWriteBytes(result.AsSpan(parsed.Mh,4),radius);
        foreach(var (start,n) in new[]{(parsed.ModelBBoxAt,4),(parsed.BoneBBoxAt,(int)parsed.BoneCount)})
            for(int box=0;box<n;box++)for(int axis=0;axis<3;axis++)
            {int at=start+32*box+4*axis;BitConverter.TryWriteBytes(result.AsSpan(at,4),Math.Min(BitConverter.ToSingle(result,at),min[axis]));BitConverter.TryWriteBytes(result.AsSpan(at+16,4),Math.Max(BitConverter.ToSingle(result,at+16),max[axis]));}
        return result;
    }
}
