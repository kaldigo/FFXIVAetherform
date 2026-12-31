using System.Numerics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Aetherform.Geometry;

// Only the translation in each local reference transform changes. Shape scale
// and rotation are already in the mesh. Applying either twice distorts it.
public static class MotionBinding
{
    internal static Vector3[] Positions(string[] names,int[] parents,float[] pose)
    {
        if(names.Length!=parents.Length||pose.Length!=names.Length*12)throw new InvalidDataException("Invalid rig");
        var world=new Matrix4x4[names.Length];
        for(int i=0;i<names.Length;i++)
        {
            int a=i*12,p=parents[i];
            if(p>=i||p< -1)throw new InvalidDataException("Invalid parent");
            world[i]=Matrix4x4.CreateScale(pose[a+8],pose[a+9],pose[a+10])*
                Matrix4x4.CreateFromQuaternion(Quaternion.Normalize(new(pose[a+4],pose[a+5],pose[a+6],pose[a+7])))*
                Matrix4x4.CreateTranslation(pose[a],pose[a+1],pose[a+2]);
            if(p>=0)world[i]*=world[p];
        }
        return world.Select(w=>w.Translation).ToArray();
    }

    internal static (MotionRig Rig,Vector3[] Centres,byte[] Bytes) Bind(byte[] data,IReadOnlyDictionary<string,Matrix4x4> edits)
    {
        var rig=MotionRig.Read(data)??throw new InvalidDataException("Invalid AF reference skeleton");
        var raw=MemoryMarshal.AsBytes(rig.Pose.AsSpan());
        int offset=data.AsSpan().IndexOf(raw);
        if(raw.Length==0||offset<0||data.AsSpan().LastIndexOf(raw)!=offset)throw new InvalidDataException("Ambiguous reference pose");
        var pos=Positions(rig.Names.ToArray(),rig.Parents.ToArray(),rig.Pose);
        var change=PivotChanges(rig.Names.ToArray(),rig.Parents.ToArray(),pos,edits);
        var copy=(byte[])data.Clone();
        var dest=MemoryMarshal.Cast<byte,float>(copy.AsSpan(offset,raw.Length));
        var linear=new Matrix4x4[pos.Length];
        for(int i=0;i<pos.Length;i++)
        {
            int a=12*i,p=rig.Parents[i];var t=rig.Pose;
            linear[i]=Matrix4x4.CreateScale(t[a+8],t[a+9],t[a+10])*
                Matrix4x4.CreateFromQuaternion(Quaternion.Normalize(new(t[a+4],t[a+5],t[a+6],t[a+7])));
            var d=change[i];
            if(p>=0)
            {
                linear[i]*=linear[p];
                if(!Matrix4x4.Invert(linear[p],out var inv))throw new InvalidDataException("Singular AF joint");
                d=Vector3.TransformNormal(d-change[p],inv);
            }
            if(!float.IsFinite(d.LengthSquared()))throw new InvalidDataException("Nonfinite AF joint");
            if(d.LengthSquared()>1e-16f){dest[a]+=d.X;dest[a+1]+=d.Y;dest[a+2]+=d.Z;}
            pos[i]+=change[i];
        }
        return (rig,pos,copy);
    }

    internal static Vector3[] PivotChanges(string[] names,int[] parents,Vector3[] pos,IReadOnlyDictionary<string,Matrix4x4> edits)
    {
        var delta=BodyGeometryMorph.PivotDeltas(edits);
        var change=names.Select(n=>delta.GetValueOrDefault(n)).ToArray();
        const float tolerance=.00005f;
        for(int p=0;p<pos.Length;p++)
        {
            var group=Enumerable.Range(p+1,pos.Length-p-1).Where(i=>parents[i]==p&&Vector3.Distance(pos[p],pos[i])<tolerance).ToArray();
            if(group.Length>=2&&group.Append(p).Count(i=>change[i].Length()<tolerance)*2>group.Length+1)
                foreach(int i in group)change[i]=Vector3.Zero;
        }
        return change;
    }

    public static byte[] Apply(byte[] model,ShapeRefit selection,string slot,string job,
        System.Diagnostics.ProcessStartInfo worker,CancellationToken token)
    {
        var source=File.ReadAllBytes(selection.BindingSource!);
        var edits=selection.Morph!.Matrices();
        var (rig,points,_)=Bind(source,edits);
        var surface=slot switch{"_glv"=>selection.HandSource,"_sho"=>selection.FootSource,_=>null};
        var part=slot switch{"_glv"=>"_top","_sho"=>"_dwn",_=>slot};
        if(surface==null||!Path.IsPathFullyQualified(surface))surface=Path.Combine(selection.Body,"visible"+part+".mdl");
        var target=BodyGeometryMorph.Apply(File.ReadAllBytes(surface),edits);
        // Evaluate in the same race space as the wearer. Only indexed weight
        // rows return to the common model, before both clearance variants.
        void Snapshot(string name,byte[] bytes)
        {
            var posed=RuntimeSource.RaceSpace(bytes,selection.BindingRace,selection.BindingDeformer,source,true);
            string path=Path.Combine(job,name+".mdl");
            Aether.IO.AtomicFile.WriteAllBytes(path,posed);
            RuntimeSource.Inspect(path,Path.Combine(job,name));
        }
        Snapshot("motion_cloth",model);
        Snapshot("motion_skin",target);
        Aether.IO.AtomicFile.WriteAllText(Path.Combine(job,"motion_bind.json"),
            System.Text.Json.JsonSerializer.Serialize(new {rig.Names,rig.Parents,
                points=points.Select(v=>new[]{v.X*1000,v.Y*1000,v.Z*1000})}));
        return SkirtMotion.Patch(model,job,worker,token,"motion_bind.py","motion_rows.json");
    }

    public static string Cached(string cache,string path,string revision,IReadOnlyDictionary<string,Matrix4x4> edits)
    {
        var data=File.ReadAllBytes(path);
        string key=Convert.ToHexStringLower(SHA256.HashData(data));
        string target=Path.Combine(cache,key+"-"+revision+".sklb");
        if(!File.Exists(target))Aether.IO.AtomicFile.WriteAllBytes(target,Bind(data,edits).Bytes);
        return target;
    }
}
