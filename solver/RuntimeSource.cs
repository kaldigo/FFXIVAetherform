using System.Security.Cryptography;
using System.Text.Json;
using Proteus.Services;
using XivLiveMesh;

namespace Aetherform.Geometry;

// Native observations only. No outfit registrations or behavioural labels.
public static class RuntimeSource
{
    public static byte[] RaceSpace(byte[] bytes,ushort race,byte[]? deformer,byte[]? skeleton,bool back=false)
    {
        if(race==201 || back&&race==101)return bytes;
        var rig=skeleton==null?null:HavokSkeleton.Read(skeleton);
        if(rig==null||deformer==null)throw new InvalidDataException("Missing race skeleton or deformer.");
        var parents=rig.ParentMap();
        if(back)BodyGeometryMorph.SupplyMissingParents(parents);
        var wearer=new RacialModelBake.Wearer(race,parents,new PbdFile(deformer));
        var route=new RacialModelBake.Route(race,201,race!=101);
        string? refusal;
        return (back?route.Back(bytes,wearer,out refusal):route.Into(bytes,wearer,out refusal))??throw new InvalidDataException(refusal);
    }

    public static string Inspect(string sourcePath,string folder,Func<string,string>? shader=null)
    {
        Directory.CreateDirectory(folder);string materials=Path.Combine(folder,"materials");Directory.CreateDirectory(materials);
        byte[] bytes=File.ReadAllBytes(sourcePath);var layout=SecondSkinWriter.Parse(bytes);
        object Mesh(int id)
        {
            int h=layout.MeshStart+36*id,first=BitConverter.ToInt32(bytes,h+16);
            return new{id,vertexCount=BitConverter.ToUInt16(bytes,h),indexCount=BitConverter.ToInt32(bytes,h+4),indexOffset=layout.Ib+2*first,startIndex=first,
                material=layout.MatNames[BitConverter.ToUInt16(bytes,h+8)],subMeshStart=BitConverter.ToUInt16(bytes,h+10),subMeshCount=BitConverter.ToUInt16(bytes,h+12),
                fields=layout.Decls[id].Select(f=>new{usage=(int)f.Usage,usageIndex=(int)f.UsageIndex,type=(int)f.Type,stream=(int)f.Stream,offset=layout.Vb+BitConverter.ToInt32(bytes,h+20+4*f.Stream)+f.Offset,stride=(int)bytes[h+32+f.Stream]}),
                palette=layout.BoneTables[BitConverter.ToUInt16(bytes,h+14)].Select(i=>layout.BoneNames[i])};
        }
        var submeshes=Enumerable.Range(0,Enumerable.Range(layout.Lod0MeshIndex,layout.Lod0MeshCount).Max(m=>(int)BitConverter.ToUInt16(bytes,layout.MeshStart+36*m+10)+BitConverter.ToUInt16(bytes,layout.MeshStart+36*m+12)))
            .Select(i=>new{IndexOffset=BitConverter.ToUInt32(bytes,layout.SubmeshStart+16*i),IndexCount=BitConverter.ToUInt32(bytes,layout.SubmeshStart+16*i+4),AttributeMask=BitConverter.ToUInt32(bytes,layout.SubmeshStart+16*i+8)}).ToArray();
        var shapeMeshes=new List<object>();var shapeValues=new List<object>();var shapes=new List<object>();
        foreach(var shape in layout.Shapes.Values)
        {
            int start=shapeMeshes.Count;
            foreach(var mesh in shape)
            {
                int offset=shapeValues.Count;
                foreach(var value in mesh.Values)shapeValues.Add(new{BaseIndicesIndex=value.Base,ReplacingVertexIndex=value.Replace});
                shapeMeshes.Add(new{MeshIndexOffset=mesh.MeshIndexOffset,ShapeValueOffset=offset,ShapeValueCount=shapeValues.Count-offset});
            }
            shapes.Add(new{ShapeMeshStartIndex=new[]{start,0,0},ShapeMeshCount=new[]{shapeMeshes.Count-start,0,0}});
        }
        string hash=Convert.ToHexStringLower(SHA256.HashData(bytes));
        var snapshot=new{schema=1,modelToMm=1000,sourcePath=Path.GetFullPath(sourcePath),sha256=hash,
            levels=new[]{new{id=0,meshes=Enumerable.Range(layout.Lod0MeshIndex,layout.Lod0MeshCount).Select(Mesh)}},
            tables=new{Bones=layout.BoneNames,Materials=layout.MatNames,Attributes=layout.AttrNames,SubMeshes=submeshes,Shapes=shapes,ShapeMeshes=shapeMeshes,ShapeValues=shapeValues}};
        Aether.IO.AtomicFile.WriteAllText(Path.Combine(folder,"snapshot.json"),JsonSerializer.Serialize(snapshot));
        var observed=layout.MatNames.Select(name=>new{path=name.TrimStart('/'),material=new{ShaderPackage=new{Name=shader?.Invoke(name)??(SecondSkinWriter.IsBodySkinMaterial(name)?"skin.shpk":"character.shpk")}}});
        Aether.IO.AtomicFile.WriteAllText(Path.Combine(materials,"materials.json"),JsonSerializer.Serialize(observed));
        Aether.IO.AtomicFile.WriteAllText(Path.Combine(materials,"model-hashes.json"),JsonSerializer.Serialize(new{gear=hash}));
        return Path.Combine(folder,"snapshot.json");
    }
}
