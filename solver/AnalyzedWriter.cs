using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;
using Proteus.Services;
using static Aetherform.Geometry.SkinCoverage;

namespace Aetherform.Geometry;

public static class AnalyzedWriter
{
    private static IEnumerable<object> OriginalSkinSurface(byte[] bytes, bool includeClothing=false, bool positionsOnly=false)
    {
        var source=SecondSkinWriter.Parse(bytes);
        for(int mesh=source.Lod0MeshIndex;mesh<source.Lod0MeshIndex+source.Lod0MeshCount;mesh++)
        {
            int h=source.MeshStart+36*mesh,n=BitConverter.ToUInt16(bytes,h),count=BitConverter.ToInt32(bytes,h+4),first=BitConverter.ToInt32(bytes,h+16);
            bool skin=source.MatNames[BitConverter.ToUInt16(bytes,h+8)].Contains("b0001",StringComparison.OrdinalIgnoreCase);
            if(!skin && !includeClothing)continue;
            float[][] Read(byte usage)
            {
                var f=source.Decls[mesh].First(f=>f.Usage==usage);var rows=new float[n][];var values=new float[4];
                for(int i=0;i<n;i++)
                {
                    SecondSkinWriter.ReadTyped(bytes,source.Vb+BitConverter.ToInt32(bytes,h+20+4*f.Stream)+i*bytes[h+32+f.Stream]+f.Offset,f.Type,values);
                    rows[i]=values.Take(3).Select(v=>usage==0?v*1000:f.Type==8?2*v-1:v).ToArray();
                }
                return rows;
            }
            var p=Read(0);var normal=positionsOnly?null:Read(3);var uv=positionsOnly?null:Read(4);
            for(int i=0;i<count;i+=3)
            {
                int[] ids=Enumerable.Range(0,3).Select(k=>(int)BitConverter.ToUInt16(bytes,source.Ib+2*(first+i+k))).ToArray();
                var position=ids.Select(j=>p[j]).ToArray();
                if(positionsOnly) { yield return position; continue; }
                yield return new{skin,position,normal=ids.Select(j=>normal![j]).ToArray(),
                    uv=ids.Select(j=>uv![j].Take(2)).ToArray()};
            }
        }
    }
    private static Dictionary<string,Vector3[]> BoundaryEdges(byte[] bytes)
    {
        var source=SecondSkinWriter.Parse(bytes);var edges=new Dictionary<string,(int Count,Vector3[] Points)>();
        string Key(Vector3 p)=>$"{Math.Round(p.X*1000)}/{Math.Round(p.Y*1000)}/{Math.Round(p.Z*1000)}";
        for(int mesh=source.Lod0MeshIndex;mesh<source.Lod0MeshIndex+source.Lod0MeshCount;mesh++)
        {
            int h=source.MeshStart+36*mesh,n=BitConverter.ToUInt16(bytes,h),count=BitConverter.ToInt32(bytes,h+4),first=BitConverter.ToInt32(bytes,h+16);
            var f=source.Decls[mesh].First(f=>f.Usage==0);var p=new Vector3[n];var value=new float[4];
            for(int i=0;i<n;i++){SecondSkinWriter.ReadTyped(bytes,source.Vb+BitConverter.ToInt32(bytes,h+20+4*f.Stream)+i*bytes[h+32+f.Stream]+f.Offset,f.Type,value);p[i]=1000*new Vector3(value[0],value[1],value[2]);}
            for(int i=0;i<count;i+=3)for(int c=0;c<3;c++)
            {
                var a=p[BitConverter.ToUInt16(bytes,source.Ib+2*(first+i+c))];var b=p[BitConverter.ToUInt16(bytes,source.Ib+2*(first+i+(c+1)%3))];
                string ka=Key(a),kb=Key(b);string key=string.CompareOrdinal(ka,kb)<0?ka+":"+kb:kb+":"+ka;
                edges[key]=(edges.TryGetValue(key,out var old)?old.Count+1:1,new[]{a,b});
            }
        }
        return edges.Where(e=>e.Value.Count==1).ToDictionary(e=>e.Key,e=>e.Value.Points);
    }
    public static void InspectBodies(string path)
    {
        using var doc=JsonDocument.Parse(File.ReadAllBytes(path));var config=doc.RootElement;
        var targets=config.GetProperty("targets").Deserialize<Dictionary<string,string>>()!;
        var options=config.TryGetProperty("legOptions",out var a)?a.Deserialize<string[]>()!:Array.Empty<string>();var result=new Dictionary<string,object>();
        foreach(string slot in new[]{"_top","_dwn"})
        {
            byte[] bytes=File.ReadAllBytes(targets[slot]);if(slot=="_dwn")GarmentFit.ApplyLegShapes(bytes,options);
            var source=SecondSkinWriter.Parse(bytes);var chart=new NativeSkinChart(bytes);int mesh=chart.Mesh,h=source.MeshStart+36*mesh;
            var position=source.Decls[mesh].First(f=>f.Usage==0);var normal=source.Decls[mesh].First(f=>f.Usage==3);var uv=source.Decls[mesh].First(f=>f.Usage==4&&f.UsageIndex==0);
            float[] Read(SecondSkinWriter.VElem f,int vertex){var v=new float[4];SecondSkinWriter.ReadTyped(bytes,source.Vb+BitConverter.ToInt32(bytes,h+20+4*f.Stream)+vertex*bytes[h+32+f.Stream]+f.Offset,f.Type,v);return v;}
            var rows=chart.RenderCorners.Distinct().Order().Select(vertex=>new{vertex,position=Read(position,vertex).Take(3),normal=Read(normal,vertex).Take(3),uv=Read(uv,vertex).Take(2),weights=SurfaceSkinning.Read(bytes,source,mesh,vertex).ToDictionary(p=>p.Key,p=>(int)MathF.Round(255*p.Value))}).ToArray();
            result[slot]=new{indices=chart.RenderCorners,vertices=rows};
        }
        // Hand and foot skin have their own topology. Keep these out of the UV-indexed ring atlas.
        result["contactExtras"]=new[]{"_glv","_sho"}.Where(targets.ContainsKey)
            .SelectMany(slot=>OriginalSkinSurface(File.ReadAllBytes(targets[slot]),positionsOnly:true)).ToArray();
        if(config.TryGetProperty("originals",out var originalConfig))
        {
            var original=originalConfig.Deserialize<Dictionary<string,string>>()!;
            var upperEdges=BoundaryEdges(File.ReadAllBytes(original["_top"]));var lowerEdges=BoundaryEdges(File.ReadAllBytes(original["_dwn"]));
            result["sourceInterfaces"]=upperEdges.Where(e=>lowerEdges.ContainsKey(e.Key)).Select(e=>e.Value.Select(v=>new[]{v.X,v.Y,v.Z}).ToArray()).ToArray();
            result["sourceContactExtras"]=new[]{"_glv","_sho"}.Where(s=>original.ContainsKey(s)&&targets.ContainsKey(s))
                .SelectMany(slot=>OriginalSkinSurface(File.ReadAllBytes(original[slot]),positionsOnly:true)).ToArray();
            result["ringReference"]=new[]{"_top","_dwn"}.SelectMany(slot=>OriginalSkinSurface(File.ReadAllBytes(original[slot]),true)).ToArray();
            result["sourceSkinSurface"]=original.Values.SelectMany(p=>OriginalSkinSurface(File.ReadAllBytes(p))).ToArray();
        }
        Aether.IO.AtomicFile.WriteAllText(config.GetProperty("output").GetString()!,JsonSerializer.Serialize(result));
    }
    public sealed record Vertex(int Group,int NativeFace,double[] Bary,double[] PositionMm,double[] Normal,double[] Uv,int AfFace,double[] AfBary,double[] SourcePositionMm,double[] SourceBodyAnchorMm,int? RenderAfFace=null,double[]? RenderAfBary=null,bool WaistPin=false,bool FittingSkin=false,Dictionary<string,int>? ArmWeights=null);
    public sealed record Face(int Id,int Submesh,bool Shaped,Vertex[] Corners) { public int Band {get;init;} = -1; }
    public sealed record Draw(int Mesh,bool Skin,Face[] Faces) { public string? Coverage {get;init;} }
    public sealed record Job(string Source,string SourceSha256,string Output,string Report,string ChestOption,string LegOption,string[] LegOptions,
        Dictionary<string,string> Originals,Dictionary<string,string> Targets,Dictionary<int,double[]?[]> NativePositions,Dictionary<int,int[]> HeldNative,Draw[] Meshes,Dictionary<int,Dictionary<string,int>>? Movement=null);

    private static readonly JsonSerializerOptions Json=new(){PropertyNameCaseInsensitive=true,WriteIndented=true};
    private static Vector3 V(double[] a)=>new((float)a[0],(float)a[1],(float)a[2]);
    // The native shape updater walks adjacent submesh index offsets. Reordered
    // draw ranges require the complete records (including masks and bone maps)
    // to follow that order, or its unsigned copy length can underflow.
    internal static void OrderSubmeshes(byte[] data)
    {
        var layout=SecondSkinWriter.Parse(data);
        for(int mesh=layout.Lod0MeshIndex;mesh<layout.Lod0MeshIndex+layout.Lod0MeshCount;mesh++)
        {
            int h=layout.MeshStart+36*mesh,first=BitConverter.ToUInt16(data,h+10),count=BitConverter.ToUInt16(data,h+12);
            // Empty ranges share the next draw offset and must precede its indices.
            var records=Enumerable.Range(0,count).Select(i=>data.AsSpan(layout.SubmeshStart+16*(first+i),16).ToArray())
                .OrderBy(r=>BitConverter.ToUInt32(r,0)).ThenBy(r=>BitConverter.ToUInt32(r,4)).ToArray();
            long end=BitConverter.ToUInt32(data,h+16),limit=end+BitConverter.ToUInt32(data,h+4);
            for(int i=0;i<records.Length;i++)
            {
                long start=BitConverter.ToUInt32(records[i],0),length=BitConverter.ToUInt32(records[i],4);
                if(start<end || start+length>limit || length%3!=0)
                    throw new InvalidDataException($"Overlapping or out-of-range native submesh index span in mesh {mesh}, record {i}, start {start}, length {length}, expected {end} to {limit}");
                end=start+length;records[i].CopyTo(data,layout.SubmeshStart+16*(first+i));
            }
        }
    }
    private static Quaternion Rotation(Vector3 a,Vector3 b)
    {
        a=Vector3.Normalize(a);b=Vector3.Normalize(b);float dot=Vector3.Dot(a,b);
        if(dot<-.999999f){var axis=Vector3.Cross(a,Math.Abs(a.X)<.9?Vector3.UnitX:Vector3.UnitY);return Quaternion.CreateFromAxisAngle(Vector3.Normalize(axis),MathF.PI);}
        return Quaternion.Normalize(new Quaternion(Vector3.Cross(a,b),1+dot));
    }
    private static int Components(byte type)=>type switch{0=>1,1 or 13=>2,2=>3,_=>4};
    private static void Store(byte[] bytes,int at,byte type,ReadOnlySpan<float> value)
    {
        for(int c=0;c<Components(type);c++)
            if(type is 13 or 14)BitConverter.TryWriteBytes(bytes.AsSpan(at+2*c),(Half)value[c]);
            else if(type is 5 or 8)bytes[at+c]=(byte)Math.Clamp(MathF.Round(value[c]*(type==8?255:1)),0,255);
            else if(type<=3)BitConverter.TryWriteBytes(bytes.AsSpan(at+4*c),value[c]);
            else throw new InvalidDataException("Unsupported emitted field type "+type);
    }
    private static void Frame(byte[] row,byte[] declaration,int[] strides,Vector3 wanted)
    {
        int At(int j)=>strides.Take(declaration[j]).Sum()+declaration[j+1];
        int normal=Enumerable.Range(0,17).Select(i=>8*i).First(i=>declaration[i]!=255&&declaration[i+3]==3);
        var value=new float[4];byte type=declaration[normal+2];SecondSkinWriter.ReadTyped(row,At(normal),type,value);
        Vector3 n=new(value[0],value[1],value[2]);if(type==8)n=2*n-Vector3.One;
        if(!float.IsFinite(wanted.X)||!float.IsFinite(wanted.Y)||!float.IsFinite(wanted.Z)||wanted.LengthSquared()<1e-12)throw new InvalidDataException("Undefined emitted normal");
        bool missingNormal=!float.IsFinite(n.X)||!float.IsFinite(n.Y)||!float.IsFinite(n.Z)||n.LengthSquared()<1e-12;
        var unitWanted=Vector3.Normalize(wanted);
        var q=missingNormal?Quaternion.Identity:Rotation(n,wanted);
        foreach(int j in Enumerable.Range(0,17).Select(i=>8*i).Where(i=>declaration[i]!=255&&declaration[i+3] is 3 or 5 or 6))
        {
            type=declaration[j+2];SecondSkinWriter.ReadTyped(row,At(j),type,value);n=new(value[0],value[1],value[2]);if(type==8)n=2*n-Vector3.One;
            // Native padding and collapsed alternate-shape ranges can have
            // no incident geometric frame. The accepted reconstructed normal
            // is authoritative there; valid source frames retain their path.
            bool missing=!float.IsFinite(n.X)||!float.IsFinite(n.Y)||!float.IsFinite(n.Z)||n.LengthSquared()<1e-12;
            if(missingNormal||missing)
            {
                if(declaration[j+3]==3)n=unitWanted;
                else
                {
                    if(!missing)n-=Vector3.Dot(n,unitWanted)*unitWanted;
                    if(missing||n.LengthSquared()<1e-12)
                    {
                        var axis=Math.Abs(unitWanted.X)<=Math.Abs(unitWanted.Y)&&Math.Abs(unitWanted.X)<=Math.Abs(unitWanted.Z)?Vector3.UnitX:Math.Abs(unitWanted.Y)<=Math.Abs(unitWanted.Z)?Vector3.UnitY:Vector3.UnitZ;
                        n=Vector3.Normalize(Vector3.Cross(axis,unitWanted));
                        if(declaration[j+3]==6)n=Vector3.Cross(unitWanted,n);
                    }
                }
            }
            n=Vector3.Normalize(missingNormal||missing?n:Vector3.Transform(n,q));if(type==8)n=(n+Vector3.One)*.5f;
            value[0]=n.X;value[1]=n.Y;value[2]=n.Z;Store(row,At(j),type,value);
        }
    }

    public static object Write(string jobPath) => WriteWithLimbs(jobPath, Array.Empty<byte[]>());

    internal static object WriteWithLimbs(string jobPath, IEnumerable<byte[]> limbs)
    {
        bool generatedField=Path.GetExtension(jobPath)==".af5";
        var job=generatedField ? PackedDraws.Read(jobPath,Json) :
            JsonSerializer.Deserialize<Job>(File.ReadAllBytes(jobPath),Json)??throw new InvalidDataException("Invalid native job");
        byte[] original=File.ReadAllBytes(job.Source);
        var inputHashes=job.Originals.Values.Concat(job.Targets.Values).Append(job.Source).Distinct().ToDictionary(p=>p,p=>Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(p))));
        if(Convert.ToHexStringLower(SHA256.HashData(original))!=job.SourceSha256)throw new InvalidDataException("Native source changed");
        if(File.Exists(job.Output))throw new IOException("Native output already exists");
        var source=SecondSkinWriter.Parse(original);var bodies=job.Targets.ToDictionary(p=>p.Key,p=>File.ReadAllBytes(p.Value));GarmentFit.ApplyLegShapes(bodies["_dwn"],job.LegOptions);
        if(job.Meshes.SelectMany(d=>d.Faces).SelectMany(f=>f.Corners).Any(v=>v.SourcePositionMm==null||v.SourcePositionMm.Length!=3||v.SourcePositionMm.Any(x=>!double.IsFinite(x))||v.SourceBodyAnchorMm==null||v.SourceBodyAnchorMm.Length!=3||v.SourceBodyAnchorMm.Any(x=>!double.IsFinite(x))))
            throw new InvalidDataException("Final-vertex movement requires reconstructed source positions");
        byte[] posed=(byte[])original.Clone();
        int analyzedShapeVertices=0;
        foreach(var d in job.Meshes)
        {
            int h=source.MeshStart+36*d.Mesh,first=BitConverter.ToInt32(original,h+16),count=BitConverter.ToInt32(original,h+4);
            var geometry=new GarmentClearance.Mesh(source,d.Mesh);
            var indices=Enumerable.Range(0,count).Select(i=>(int)BitConverter.ToUInt16(original,source.Ib+2*(first+i))).ToArray();
            var replacements=source.Shapes.Values.SelectMany(s=>s.Where(e=>e.MeshIndexOffset==first))
                .SelectMany(e=>e.Values.Select(v=>((int)v.Base,(int)v.Replace))).ToArray();
            analyzedShapeVertices+=AnalyzedShapeTransfer.Fill(geometry.P,indices,job.NativePositions[d.Mesh],replacements);
        }
        foreach(var (mesh,positions) in job.NativePositions)
        {
            int h=source.MeshStart+36*mesh,count=BitConverter.ToUInt16(original,h);var field=source.Decls[mesh].First(e=>e.Usage==0);
            if(positions.Length!=count)throw new InvalidDataException("Native target count differs");
            int start=source.Vb+BitConverter.ToInt32(original,h+20+4*field.Stream)+field.Offset,stride=original[h+32+field.Stream];
            for(int i=0;i<count;i++)if(positions[i] is {} p)SecondSkinWriter.WriteXYZ(posed,start+i*stride,field.Type,(float)(p[0]/1000),(float)(p[1]/1000),(float)(p[2]/1000));
        }
        var charts=bodies.ToDictionary(p=>p.Key,p=>new NativeSkinChart(p.Value));
        var finalMotion=new BodyMotionTransfer.FinalSampler(new[]{"_top","_dwn"}.Select(s=>File.ReadAllBytes(job.Originals[s])),bodies,charts);
        byte[] converted=posed;
        var motion=SecondSkinWriter.Parse(converted);var cache=new Dictionary<(int,int),Dictionary<string,float>>();
        Dictionary<string,float> Sample(int mesh,int vertex)
        {
            if(!cache.TryGetValue((mesh,vertex),out var result))cache[(mesh,vertex)]=result=SurfaceSkinning.Read(original,source,mesh,vertex);
            return result;
        }
        int[] SourceIndices(int mesh)
        {
            int h=source.MeshStart+36*mesh,n=BitConverter.ToInt32(original,h+4),at=source.Ib+2*BitConverter.ToInt32(original,h+16);
            return Enumerable.Range(0,n).Select(i=>(int)BitConverter.ToUInt16(original,at+2*i)).ToArray();
        }
        var indicesByMesh=job.Meshes.ToDictionary(d=>d.Mesh,d=>SourceIndices(d.Mesh));
        var joins=ClothSubdivision.IdentifyJoins(source);
        var protectedNative=new Dictionary<int,HashSet<int>>();
        var sourceGeometry=new Dictionary<int,GarmentClearance.Mesh>();
        foreach(var d in job.Meshes)
        {
            var geometry=new GarmentClearance.Mesh(source,d.Mesh);sourceGeometry[d.Mesh]=geometry;
            var authored=Enumerable.Range(0,geometry.P.Length).Select(v=>Sample(d.Mesh,v)).ToArray();
            var fixedVertices=d.Skin?new HashSet<int>():BodyMotionTransfer.RigidVertices(geometry,authored);
            foreach(var edge in joins.Keys.Where(e=>e.Mesh==d.Mesh))
            {
                fixedVertices.Remove(edge.A);fixedVertices.Remove(edge.B);
                foreach(int v in new[]{edge.A,edge.B})if(geometry.ShapeTargets.TryGetValue(v,out var variants))fixedVertices.ExceptWith(variants);
            }
            fixedVertices.UnionWith(job.HeldNative[d.Mesh]);protectedNative[d.Mesh]=fixedVertices;
        }
        var groups=new Dictionary<int,(int Capacity,Draw Draw,Vertex Vertex)>();
        var skinGroups=job.Meshes.Where(d=>d.Skin).SelectMany(d=>d.Faces).SelectMany(f=>f.Corners).Select(v=>v.Group).ToHashSet();
        Dictionary<string,float> Weights(Draw d,Vertex v,int[]? alternate=null)
        {
            var result=new Dictionary<string,float>();var ids=indicesByMesh[d.Mesh];
            for(int k=0;k<3;k++)foreach(var (name,value) in Sample(d.Mesh,alternate?[k]??ids[3*v.NativeFace+k]))result[name]=result.GetValueOrDefault(name)+(float)v.Bary[k]*value;
            return result;
        }
        foreach(var d in job.Meshes)foreach(var face in d.Faces)foreach(var v in face.Corners)
        {
            int capacity=d.Skin || job.Movement!=null ? 8 : 4;
            if(!groups.TryGetValue(v.Group,out var old)||capacity<old.Capacity)groups[v.Group]=(capacity,d,v);
        }
        Dictionary<string,float> FinalWeights(Draw d,Vertex v,int capacity,Vector3 fitted,int[]? alternate=null,Vector3 sourceShift=default)
        {
            if(generatedField && !d.Skin)
            {
                if (job.Movement==null || !job.Movement.TryGetValue(v.Group,out var generated) || generated.Count>capacity ||
                    generated.Values.Sum()!=255 || generated.Values.Any(q=>q<=0))
                    throw new InvalidDataException("Incomplete generated movement field");
                return generated.ToDictionary(p=>p.Key,p=>p.Value/255f);
            }
            var ids=alternate??indicesByMesh[d.Mesh].AsSpan(3*v.NativeFace,3).ToArray();
            if(v.ArmWeights is { } arm)
            {
                if(!d.Skin || arm.Count>capacity || arm.Values.Any(x=>x<=0) || arm.Values.Sum()!=255)
                    throw new InvalidDataException("Invalid shared arm binding");
                return arm.ToDictionary(p=>p.Key,p=>(float)p.Value);
            }
            if(v.FittingSkin)
            {
                if(!d.Skin || v.AfBary.Length!=3 || v.AfBary.Any(x=>!double.IsFinite(x)||x< -1e-6) || Math.Abs(v.AfBary.Sum()-1)>1e-6)
                    throw new InvalidDataException("Invalid fitting skin address");
                int topCount=charts["_top"].Render.Length;
                bool top=v.AfFace<topCount;
                return charts[top?"_top":"_dwn"].Motion(top?v.AfFace:v.AfFace-topCount,new Point(v.AfBary[1],v.AfBary[2]))
                    .Where(p=>p.Value.Mass>0).ToDictionary(p=>p.Key,p=>(float)p.Value.Mass);
            }
            if(v.WaistPin)
            {
                if(v.AfBary.Length!=3 || v.AfBary.Count(w=>w==1)!=1 || v.AfBary.Count(w=>w==0)!=2)
                    throw new InvalidDataException("Invalid waist vertex address");
                var weights=charts["_top"].Motion(v.AfFace,new Point(v.AfBary[1],v.AfBary[2]))
                    .Where(p=>p.Value.Mass>0).ToDictionary(p=>p.Key,p=>(float)p.Value.Mass);
                if(weights.Count>capacity)throw new InvalidDataException("Waist influences exceed vertex capacity");
                return weights;
            }
            float blend=(float)Enumerable.Range(0,3).Where(k=>!protectedNative[d.Mesh].Contains(ids[k])).Sum(k=>v.Bary[k]);
            return finalMotion.Fit(V(v.SourcePositionMm)+sourceShift,fitted,V(v.SourceBodyAnchorMm),Weights(d,v,alternate),v.AfFace,new Point(v.AfBary[1],v.AfBary[2]),capacity,Math.Clamp(blend,0,1),skinGroups.Contains(v.Group));
        }
        NativeSkinChart.Influence[] Pack(Dictionary<string,float> w,int capacity)
        {
            var values=w.Where(p=>p.Value>1e-10).OrderByDescending(p=>p.Value).ThenBy(p=>p.Key,StringComparer.Ordinal).Take(capacity).ToArray();
            double total=values.Sum(p=>(double)p.Value);if(total<=0)throw new InvalidDataException("Empty emitted skinning");
            var scaled=values.Select(p=>255*p.Value/total).ToArray();var bytes=scaled.Select(v=>(int)Math.Floor(v)).ToArray();
            foreach(int i in Enumerable.Range(0,values.Length).OrderByDescending(i=>scaled[i]-bytes[i]).Take(255-bytes.Sum()))bytes[i]++;
            return values.Select((p,i)=>new NativeSkinChart.Influence(p.Key,checked((byte)bytes[i]))).Where(p=>p.Weight>0).ToArray();
        }
        var groupWeights=groups.ToDictionary(p=>p.Key,p=>Pack(FinalWeights(p.Value.Draw,p.Value.Vertex,p.Value.Capacity,V(p.Value.Vertex.PositionMm)),p.Value.Capacity));
        if(job.Movement!=null)
        {
            foreach(var (group,row) in job.Movement)
            {
                var target=groups[group];
                if(skinGroups.Contains(group)||target.Vertex.WaistPin||row.Count>target.Capacity||row.Values.Sum()!=255||row.Values.Any(x=>x<=0))
                    throw new InvalidDataException("Invalid movement field for physical group "+group);
                groupWeights[group]=row.OrderByDescending(p=>p.Value).ThenBy(p=>p.Key,StringComparer.Ordinal)
                    .Select(p=>new NativeSkinChart.Influence(p.Key,checked((byte)p.Value))).ToArray();
            }
        }
        var movementPacking=groups.Select(p=>
        {
            var authored=Weights(p.Value.Draw,p.Value.Vertex).Where(w=>!finalMotion.BodyBones.Contains(w.Key)).ToDictionary();
            var packed=groupWeights[p.Key].Where(w=>!finalMotion.BodyBones.Contains(w.Bone)).ToDictionary(w=>w.Bone,w=>w.Weight/255d);
            return new{Reduced=authored.Keys.Except(packed.Keys).Any(),MassError=Math.Abs(authored.Values.Sum()-packed.Values.Sum())};
        }).ToArray();
        var formats=bodies.ToDictionary(p=>p.Key,p=>new SkinVertexFormat(p.Value,charts[p.Key]));
        var topBody=SecondSkinWriter.Parse(bodies["_top"]);int upper=charts["_top"].Render.Length;
        string material=topBody.MatNames[BitConverter.ToUInt16(bodies["_top"],topBody.MeshStart+36*charts["_top"].Mesh+8)];
        var lowerBody=SecondSkinWriter.Parse(bodies["_dwn"]);
        string lowerMaterial=lowerBody.MatNames[BitConverter.ToUInt16(bodies["_dwn"],lowerBody.MeshStart+36*charts["_dwn"].Mesh+8)];
        if(material!=lowerMaterial)throw new InvalidDataException("Selected upper/lower skin materials differ; use established solver");
        var perMesh=job.Meshes.ToDictionary(d=>d.Mesh,d=>d.Faces.SelectMany(f=>f.Corners).SelectMany(v=>groupWeights[v.Group].Select(w=>w.Bone)).Concat(finalMotion.BodyBones).Distinct().ToArray());
        // Shape-key vertices can retain vanilla influences absent on the AF body.
        var originalBounds=new Dictionary<string,byte[]>();
        // A combined costume can use AF finger and toe influences in
        // its cloth draws. Take those bounds from its actual limb donors.
        foreach(var limb in limbs)
        {
            var extra=SecondSkinWriter.Parse(limb);
            for(int i=0;i<extra.BoneNames.Length;i++)
                originalBounds.TryAdd(extra.BoneNames[i],extra.BoneBBoxes.AsSpan(32*i,32).ToArray());
        }
        foreach(var slot in new[]{"_top","_dwn"})
        {
            var vanilla=SecondSkinWriter.Parse(File.ReadAllBytes(job.Originals[slot]));
            for(int i=0;i<vanilla.BoneNames.Length;i++)
                originalBounds.TryAdd(vanilla.BoneNames[i],vanilla.BoneBBoxes.AsSpan(32*i,32).ToArray());
        }
        var requiredSkirt=perMesh.Values.SelectMany(x=>x).Where(k=>k.StartsWith("j_sk_",StringComparison.Ordinal)).ToHashSet();
        foreach(var donor in job.Originals.Where(p=>p.Key.StartsWith("bounds-",StringComparison.Ordinal)))
        {
            var references=SecondSkinWriter.Parse(File.ReadAllBytes(donor.Value));
            for(int i=0;i<references.BoneNames.Length;i++)
                if(requiredSkirt.Contains(references.BoneNames[i]))
                    originalBounds.TryAdd(references.BoneNames[i],references.BoneBBoxes.AsSpan(32*i,32).ToArray());
        }
        byte[] rebound=converted;
        foreach(string slot in new[]{"_top","_dwn"})
        {
            var supplied=SecondSkinWriter.Parse(bodies[slot]).BoneNames.ToHashSet();
            // A shared group may carry an authored influence from another draw.
            // Reuse its global index even when the body does not supply that bone.
            supplied.UnionWith(motion.BoneNames);
            if(slot=="_dwn") supplied.UnionWith(originalBounds.Keys);
            var required=perMesh.ToDictionary(p=>p.Key,p=>p.Value.Where(supplied.Contains).ToArray());
            rebound=SkinDrawBindings.Add(rebound,bodies[slot],material,required,job.Meshes.Where(d=>d.Skin).Select(d=>d.Mesh).ToHashSet(),originalBounds);
        }
        var equipped=new EquippedSkin();
        rebound=equipped.Prepare(rebound,job.Meshes);
        var meta=SecondSkinWriter.Parse(rebound);
        var rangeOrigins=new Dictionary<int,int[]>();
        var draws=new List<LodMeshWriter.Draw>();var emitted=new List<(int Mesh,int Face,Vertex Vertex,NativeSkinChart.Influence[] Weights)>();var outputPoints=new List<Vector3>();var margin=Vector3.Zero;var vertexCompaction=new List<object>();
        foreach(var d in job.Meshes)
        {
            if(d.Faces.Length==0)continue;
            int h=source.MeshStart+36*d.Mesh,first=BitConverter.ToInt32(original,h+16),sub=BitConverter.ToUInt16(original,h+10),subcount=BitConverter.ToUInt16(original,h+12);
            var fields=source.Decls[d.Mesh];int[] strides=Enumerable.Range(0,3).Select(s=>(int)original[h+32+s]).ToArray();
            var streams=Enumerable.Range(0,3).Select(s=>original.AsSpan(source.Vb+BitConverter.ToInt32(original,h+20+4*s),strides[s]*BitConverter.ToUInt16(original,h)).ToArray()).ToArray();
            var decl=original.AsSpan(0x44+136*d.Mesh,136).ToArray();SkinVertexFormat? skinFormat=d.Skin?formats[job.Targets.ContainsKey("_top")?"_top":"_dwn"]:null;
            if(d.Skin){decl=skinFormat!.Declaration;strides=skinFormat.Strides.Take(3).Select(x=>(int)x).ToArray();}
            bool expandWeights = !d.Skin && job.Movement != null;
            if(expandWeights)
            {
                if(strides[0]!=20 || decl[9]!=12 || decl[17]!=16 || decl[10]!=5 || decl[18]!=5)
                    throw new InvalidDataException("Unexpected clothing declaration");
                decl[10]=decl[18]=17;
                decl[17]=20;
                strides[0]=28;
            }
            var palette=meta.BoneTables[BitConverter.ToUInt16(rebound,meta.MeshStart+36*d.Mesh+14)].Select((b,i)=>(Name:meta.BoneNames[b],Id:checked((byte)i))).GroupBy(p=>p.Name).ToDictionary(g=>g.Key,g=>g.First().Id);
            var shapeMaps=source.Shapes.SelectMany(s=>s.Value.Where(e=>e.MeshIndexOffset==first).Select(e=>(Name:s.Key,Map:e.Values.ToDictionary(v=>(int)v.Base,v=>(int)v.Replace)))).ToDictionary(p=>p.Name,p=>p.Map);
            var changes=shapeMaps.Keys.ToDictionary(k=>k,k=>new List<(ushort Base,int Replace)>());var rows=new List<byte[]>();var normals=new List<Vector3>();var rest=new List<Vector3>();var after=new List<Vector3>();var indices=new List<int>();var subs=new (int,int)[subcount];
            var intern=new Dictionary<string,int>();
            var weightField=fields.First(e=>e.Usage==1);var boneField=fields.First(e=>e.Usage==2);
            byte[] Row(Vertex v,int[] ids,NativeSkinChart.Influence[] weights,Vector3 position,out Vector3 before)
            {
                var oldRow=PanelStreams.ShapeRow(streams,Enumerable.Range(0,3).Select(s=>(int)original[h+32+s]).ToArray(),fields,ids,v.Bary);
                var originalStrides=Enumerable.Range(0,3).Select(s=>(int)original[h+32+s]).ToArray();var pe=fields.First(e=>e.Usage==0);var value=new float[4];int at=originalStrides.Take(pe.Stream).Sum()+pe.Offset;
                SecondSkinWriter.ReadTyped(oldRow,at,pe.Type,value);before=new(value[0],value[1],value[2]);
                if(d.Skin)
                {
                    int renderFace=v.RenderAfFace??v.AfFace;var renderBary=v.RenderAfBary??v.AfBary;
                    if(v.RenderAfFace.HasValue!=(v.RenderAfBary is not null))throw new InvalidDataException("Incomplete skin render address");
                    string slot=renderFace<upper?"_top":"_dwn";int face=renderFace-(slot=="_top"?0:upper);var point=new Point(renderBary[1],renderBary[2]);var basis=charts[slot].Evaluate(face,point);
                    var payload=new NativeSkinChart.Payload(position*1000,basis.Normal,new Point(v.Uv[0],v.Uv[1]),weights);
                    // AF top/lower skin share the same declaration and texture atlas.
                    if(!formats[slot].Declaration.SequenceEqual(decl))throw new InvalidDataException("AF skin formats differ across body regions");
                    var encoded=formats[slot].Encode(face,point,payload,palette);
                    // UVs and vertex colours belong to the AF skin shader.
                    // Encode already wrote their destination-body values.
                    foreach(var f in fields.Where(f=>f.Usage is not (0 or 1 or 2 or 3 or 4 or 5 or 6 or 7)))
                    {
                        int destination=Enumerable.Range(0,17).Select(i=>8*i).FirstOrDefault(i=>decl[i]!=255&&decl[i+3]==f.Usage&&decl[i+4]==f.UsageIndex,-1);
                        if(destination<0)throw new InvalidDataException("AF skin declaration cannot retain source attribute "+f.Usage);
                        var oldValue=new float[4];SecondSkinWriter.ReadTyped(oldRow,originalStrides.Take(f.Stream).Sum()+f.Offset,f.Type,oldValue);
                        int targetAt=strides.Take(decl[destination]).Sum()+decl[destination+1];var targetValue=new float[4];SecondSkinWriter.ReadTyped(encoded,targetAt,decl[destination+2],targetValue);
                        for(int c=0;c<Math.Min(Components(f.Type),Components(decl[destination+2]));c++)targetValue[c]=oldValue[c];
                        if(f.Usage==4&&f.UsageIndex==0){targetValue[0]=(float)v.Uv[0];targetValue[1]=(float)v.Uv[1];}
                        Store(encoded,targetAt,decl[destination+2],targetValue);
                    }
                    return encoded;
                }
                SecondSkinWriter.WriteXYZ(oldRow,at,pe.Type,position.X,position.Y,position.Z);
                var uv=fields.First(e=>e.Usage==4&&e.UsageIndex==0);at=originalStrides.Take(uv.Stream).Sum()+uv.Offset;SecondSkinWriter.ReadTyped(oldRow,at,uv.Type,value);value[0]=(float)v.Uv[0];value[1]=(float)v.Uv[1];Store(oldRow,at,uv.Type,value);
                int wa=originalStrides.Take(weightField.Stream).Sum()+weightField.Offset,ba=originalStrides.Take(boneField.Stream).Sum()+boneField.Offset;
                if(expandWeights)
                {
                    if(wa!=12 || ba!=16)throw new InvalidDataException("Unexpected movement offsets");
                    byte[] wide=new byte[oldRow.Length+8];
                    Array.Copy(oldRow,wide,12);
                    Array.Copy(oldRow,20,wide,28,oldRow.Length-20);
                    oldRow=wide;
                    ba=20;
                }
                else { Array.Clear(oldRow,wa,4);Array.Clear(oldRow,ba,4); }
                for(int k=0;k<weights.Length;k++){oldRow[wa+k]=weights[k].Weight;oldRow[ba+k]=palette[weights[k].Bone];}
                return oldRow;
            }
            int Intern(byte[] row,Vector3 before,Vector3 normal)
            {
                string key=Convert.ToBase64String(row)+"/"+before.ToString("R")+"/"+normal.ToString("R");if(intern.TryGetValue(key,out int old))return old;
                int id=rows.Count;intern[key]=id;rows.Add(row);rest.Add(before);normals.Add(normal);
                int pe=Enumerable.Range(0,17).Select(i=>8*i).First(i=>decl[i]!=255&&decl[i+3]==0);var values=new float[4];SecondSkinWriter.ReadTyped(row,strides.Take(decl[pe]).Sum()+decl[pe+1],decl[pe+2],values);after.Add(new(values[0],values[1],values[2]));return id;
            }
            // Shape indices are 16-bit index OCCURRENCES, even when a draw has
            // more indices. Keep shape-bearing ranges early; submesh records
            // retain their identity and point to their actual buffer ranges.
            var schedule=(subcount==0?new[]{-1}:Enumerable.Range(sub,subcount)).OrderBy(domain=>d.Faces.Any(f=>f.Submesh==domain&&f.Shaped)?0:1)
                .ThenBy(domain=>d.Faces.Count(f=>f.Submesh==domain&&!f.Shaped)).ToArray();
            var ranges=schedule.Select(domain=>(Domain:domain,Slot:domain-sub,
                Faces:d.Faces.Where(f=>f.Submesh==domain).OrderByDescending(f=>f.Shaped).ToArray())).ToArray();
            int lastShape=Array.FindLastIndex(ranges.SelectMany(r=>r.Faces).ToArray(), f=>f.Shaped);
            if(d.Coverage!=null)
            {
                ranges=equipped.Split(d,ranges,sub,meta,rebound);
                rangeOrigins[d.Mesh]=ranges.Select(r=>r.Domain-sub).ToArray();
                subs=new (int,int)[ranges.Length];
            }
            else if(subcount>1 && 3L*lastShape+2>ushort.MaxValue)
            {
                // Keep every triangle, but move the unshaped tails behind all
                // shape references. Both spans inherit the same source mask.
                var parts=ranges.SelectMany(r=>r.Faces.GroupBy(f=>f.Shaped)
                    .Select(g=>(r.Domain,Shaped:g.Key,Faces:g.ToArray()))
                    .DefaultIfEmpty((r.Domain,Shaped:false,Faces:Array.Empty<Face>())))
                    .OrderByDescending(r=>r.Shaped).ToArray();
                rangeOrigins[d.Mesh]=parts.Select(r=>r.Domain-sub).ToArray();
                ranges=parts.Select((r,i)=>(r.Domain,Slot:i,r.Faces)).ToArray();
                subs=new (int,int)[ranges.Length];
            }
            foreach(var range in ranges)
            {
                int start=indices.Count;
                foreach(var face in range.Faces)foreach(var v in face.Corners)
                {
                    int[] ids=indicesByMesh[d.Mesh].AsSpan(3*v.NativeFace,3).ToArray();var weights=groupWeights[v.Group];var position=V(v.PositionMm)/1000;var normal=Vector3.Normalize(V(v.Normal));
                    int id=Intern(Row(v,ids,weights,position,out var before),before,normal);int occurrence=indices.Count;indices.Add(id);
                    emitted.Add((d.Mesh,face.Id,v,weights));
                    foreach(var (name,map) in shapeMaps)
                    {
                        var alternative=ids.ToArray();bool changed=false;
                        for(int k=0;k<3;k++)if(map.TryGetValue(3*v.NativeFace+k,out int replacement)){alternative[k]=replacement;changed|=v.Bary[k]>1e-10&&replacement!=ids[k];}
                        if(!changed)continue;
                        if(!face.Shaped)throw new InvalidDataException("Shape geometry lost its native-face domain");
                        Vector3 SamplePosition(int i){var f=motion.Decls[d.Mesh].First(e=>e.Usage==0);int mh=motion.MeshStart+36*d.Mesh;var p=new float[4];SecondSkinWriter.ReadTyped(converted,motion.Vb+BitConverter.ToInt32(converted,mh+20+4*f.Stream)+i*converted[mh+32+f.Stream]+f.Offset,f.Type,p);return new(p[0],p[1],p[2]);}
                        Vector3 shift=Vector3.Zero;for(int k=0;k<3;k++)shift+=(float)v.Bary[k]*(SamplePosition(alternative[k])-SamplePosition(ids[k]));
                        Vector3 sourceShift=Vector3.Zero;
                        var restGeometry=sourceGeometry[d.Mesh];
                        for(int k=0;k<3;k++)sourceShift+=(float)v.Bary[k]*(restGeometry.P[alternative[k]]-restGeometry.P[ids[k]]);
                        var alt=Pack(FinalWeights(d,v,groups[v.Group].Capacity,1000*(position+shift),alternative,sourceShift),groups[v.Group].Capacity);int variant=Intern(Row(v,alternative,alt,position+shift,out var oldPoint),oldPoint,normal);
                        if(variant==id)continue;
                        if(occurrence>ushort.MaxValue)
                            throw new InvalidDataException($"Refit exceeds the native shape index limit. Mesh {d.Mesh}, {name} needs index {occurrence}, maximum {ushort.MaxValue}.");
                        changes[name].Add(((ushort)occurrence,variant));
                    }
                }
                if(subcount!=0)subs[range.Slot]=(start,indices.Count-start);
            }
            if(indices.Count!=3*d.Faces.Length)throw new InvalidDataException("A native submesh was not emitted");
            byte[][] result=new byte[3][];
            for(int s=0;s<3;s++){result[s]=new byte[rows.Count*strides[s]];for(int i=0;i<rows.Count;i++)Buffer.BlockCopy(rows[i],strides.Take(s).Sum(),result[s],i*strides[s],strides[s]);}
            if(!d.Skin)PanelStreams.UpdateShading(result,strides,fields,rest.ToArray(),after.ToArray(),indices.Select(i=>(int)i).ToArray());
            for(int i=0;i<rows.Count;i++)
            {
                byte[] row=new byte[strides.Sum()];for(int s=0;s<3;s++)Buffer.BlockCopy(result[s],i*strides[s],row,strides.Take(s).Sum(),strides[s]);Frame(row,decl,strides,normals[i]);
                for(int s=0;s<3;s++)Buffer.BlockCopy(row,strides.Take(s).Sum(),result[s],i*strides[s],strides[s]);
                outputPoints.Add(after[i]);margin=Vector3.Max(margin,Vector3.Abs(after[i]-rest[i]));
            }
            int vertexCount=rows.Count;var remap=Enumerable.Range(0,vertexCount).ToArray();
            if(vertexCount>ushort.MaxValue)
            {
                // Rest positions and provisional shading frames can split an
                // encoded vertex during construction. Merge only byte-exact
                // final rows, after tangent transport and normal rebuilding.
                // No geometric, UV, weight, colour or shader tolerance applies.
                var encoded=new Dictionary<string,int>();var keep=new List<int>();
                for(int i=0;i<rows.Count;i++)
                {
                    var row=new byte[strides.Sum()];for(int s=0;s<3;s++)Buffer.BlockCopy(result[s],i*strides[s],row,strides.Take(s).Sum(),strides[s]);
                    string key=Convert.ToBase64String(row);
                    if(!encoded.TryGetValue(key,out int id)){id=keep.Count;encoded.Add(key,id);keep.Add(i);}
                    remap[i]=id;
                }
                if(keep.Count>ushort.MaxValue)throw new InvalidDataException($"Analyzed draw {d.Mesh} needs {keep.Count} distinct encoded vertices; native limit is {ushort.MaxValue}");
                var packed=new byte[3][];
                for(int s=0;s<3;s++){packed[s]=new byte[keep.Count*strides[s]];for(int i=0;i<keep.Count;i++)Buffer.BlockCopy(result[s],keep[i]*strides[s],packed[s],i*strides[s],strides[s]);}
                vertexCompaction.Add(new{mesh=d.Mesh,before=vertexCount,after=keep.Count,byteExact=true});result=packed;vertexCount=keep.Count;
            }
            ushort EncodedIndex(int id)=>checked((ushort)remap[id]);
            draws.Add(new(d.Mesh,vertexCount,result,indices.Select(EncodedIndex).ToArray(),subs,changes.ToDictionary(p=>p.Key,p=>p.Value.Select(v=>(v.Base,EncodedIndex(v.Replace))).ToArray()),decl,d.Skin?skinFormat!.Strides:new byte[]{(byte)strides[0],original[h+33],original[h+34],original[h+35]}));
        }
        byte[] output=LodMeshWriter.Replace(equipped.Apply(LodMeshWriter.ExpandRanges(rebound,rangeOrigins)),draws);
        if(ModelLodTrimmer.LodCount(output)>1)output=ModelLodTrimmer.KeepLod0(output,out var refusal)??throw new InvalidDataException("Cannot emit fitted LOD0 alone: "+refusal);
        OrderSubmeshes(output);
        if(ModelPartReader.Read(output)==null)throw new InvalidDataException("Analyzed model failed native read-back");
        var check=SecondSkinWriter.Parse(output);
        if(!check.AttrNames.SequenceEqual(meta.AttrNames)||!check.AttrNames.Take(source.AttrNames.Length).SequenceEqual(source.AttrNames)||!check.Shapes.Keys.Order().SequenceEqual(source.Shapes.Keys.Order()))throw new InvalidDataException("Native attributes or shape names were lost");
        double positionError=0,normalError=0,skinUvError=0,skinColourError=0;int checkedCorners=0;
        foreach(var d in job.Meshes)
        {
            var expected=emitted.Where(e=>e.Mesh==d.Mesh).ToArray();var decoded=new GarmentClearance.Mesh(check,d.Mesh);
            if(expected.Length!=decoded.Indices.Length)throw new InvalidDataException("Native triangle count differs from the fitted mesh");
            var actualWeights=new Dictionary<int,Dictionary<string,float>>();
            for(int i=0;i<expected.Length;i++)
            {
                var e=expected[i];int vertex=decoded.Indices[i];positionError=Math.Max(positionError,Vector3.Distance(decoded.P[vertex],V(e.Vertex.PositionMm)));
                normalError=Math.Max(normalError,Vector3.Distance(Vector3.Normalize(decoded.N[vertex]),Vector3.Normalize(V(e.Vertex.Normal))));
                if(d.Skin)
                {
                    int renderFace=e.Vertex.RenderAfFace??e.Vertex.AfFace;var renderBary=e.Vertex.RenderAfBary??e.Vertex.AfBary;
                    string slot=renderFace<upper?"_top":"_dwn";int face=renderFace-(slot=="_top"?0:upper);
                    int header=check.MeshStart+36*d.Mesh;
                    foreach(var channel in formats[slot].ShaderChannels(face,new Point(renderBary[1],renderBary[2])))
                    {
                        var expectedUv=channel.Values;
                        if(channel.Usage==4&&channel.Index==0){expectedUv[0]=(float)e.Vertex.Uv[0];expectedUv[1]=(float)e.Vertex.Uv[1];}
                        var f=check.Decls[d.Mesh].Single(f=>f.Usage==channel.Usage&&f.UsageIndex==channel.Index);var actualUv=new float[4];
                        SecondSkinWriter.ReadTyped(output,check.Vb+BitConverter.ToInt32(output,header+20+4*f.Stream)+vertex*output[header+32+f.Stream]+f.Offset,f.Type,actualUv);
                        for(int c=0;c<expectedUv.Length;c++)
                            if(channel.Usage==4)skinUvError=Math.Max(skinUvError,Math.Abs(actualUv[c]-expectedUv[c]));
                            else skinColourError=Math.Max(skinColourError,Math.Abs(actualUv[c]-expectedUv[c]));
                    }
                }
                if(!actualWeights.TryGetValue(vertex,out var weights))actualWeights[vertex]=weights=SurfaceSkinning.Read(output,check,d.Mesh,vertex);
                if(weights.Count!=(e.Weights.Length)||e.Weights.Any(w=>!weights.TryGetValue(w.Bone,out float value)||(int)MathF.Round(value*255)!=w.Weight))throw new InvalidDataException("Native bone weights differ from their emitted source lineage");
                if(e.Weights.Sum(w=>(int)w.Weight)!=255||e.Weights.Length>(d.Skin || job.Movement!=null ? 8 : 4))throw new InvalidDataException("Native weight capacity or byte mass is invalid");
                checkedCorners++;
            }
            int originalHeader=source.MeshStart+36*d.Mesh,newHeader=check.MeshStart+36*d.Mesh;
            int count=BitConverter.ToUInt16(original,originalHeader+12),start=BitConverter.ToUInt16(original,originalHeader+10),newStart=BitConverter.ToUInt16(output,newHeader+10);
            var owners=rangeOrigins.GetValueOrDefault(d.Mesh) ?? Enumerable.Range(0,count).ToArray();
            count=owners.Length;
            if(count!=BitConverter.ToUInt16(output,newHeader+12))throw new InvalidDataException("Native submesh count changed");
            var submeshOrder=draws.Single(draw=>draw.Mesh==d.Mesh).Submeshes.Select((span,i)=>(span.First,span.Item2,i)).OrderBy(x=>x.First).ThenBy(x=>x.Item2).Select(x=>x.i).ToArray();
            for(int i=0;i<count;i++)
            {
                int group=submeshOrder[i];
                uint oldMask=BitConverter.ToUInt32(original,source.SubmeshStart+16*(start+owners[group])+8);
                if(equipped.Expected(d.Mesh,group,oldMask)!=BitConverter.ToUInt32(output,check.SubmeshStart+16*(newStart+i)+8))
                    throw new InvalidDataException("Native submesh attribute masks changed");
            }
        }
        if(positionError>1.0||normalError>.025)throw new InvalidDataException("Native encoding exceeds the fitted geometry/frame error budget");
        var minimum=outputPoints.Aggregate(new Vector3(float.PositiveInfinity),Vector3.Min);var maximum=outputPoints.Aggregate(new Vector3(float.NegativeInfinity),Vector3.Max);
        for(int box=0;box<4;box++)for(int axis=0;axis<3;axis++)
        {
            int at=check.ModelBBoxAt+32*box+4*axis;
            BitConverter.TryWriteBytes(output.AsSpan(at),Math.Min(BitConverter.ToSingle(output,at),minimum[axis]));
            BitConverter.TryWriteBytes(output.AsSpan(at+16),Math.Max(BitConverter.ToSingle(output,at+16),maximum[axis]));
        }
        for(int bone=0;bone<check.BoneCount;bone++)for(int axis=0;axis<3;axis++)
        {
            int at=check.BoneBBoxAt+32*bone+4*axis;
            BitConverter.TryWriteBytes(output.AsSpan(at),BitConverter.ToSingle(output,at)-margin[axis]);
            BitConverter.TryWriteBytes(output.AsSpan(at+16),BitConverter.ToSingle(output,at+16)+margin[axis]);
        }
        foreach(var (path,expectedHash) in inputHashes)if(Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(path)))!=expectedHash)throw new IOException("Native export input changed: "+path);
        if(skinUvError>.0015)throw new InvalidDataException("Native skin UV channels differ from the AF texture layout: "+skinUvError);
        if(skinColourError>1.0/255+.0001)throw new InvalidDataException("Native skin colours differ from the AF shader inputs: "+skinColourError);
        // A job output must be new: refuse to overwrite an existing/manual model.
        string temporary=job.Output+"."+Guid.NewGuid().ToString("N")+".tmp";
        try{File.WriteAllBytes(temporary,output);File.Move(temporary,job.Output,false);}
        finally{File.Delete(temporary);}
        string hash=Convert.ToHexStringLower(SHA256.HashData(output));
        object MeshSnapshot(int id)
        {
            int h=check.MeshStart+36*id;int first=BitConverter.ToInt32(output,h+16);
            return new{id,vertexCount=BitConverter.ToUInt16(output,h),indexCount=BitConverter.ToInt32(output,h+4),indexOffset=check.Ib+2*first,startIndex=first,
                material=check.MatNames[BitConverter.ToUInt16(output,h+8)],subMeshStart=BitConverter.ToUInt16(output,h+10),subMeshCount=BitConverter.ToUInt16(output,h+12),
                fields=check.Decls[id].Select(f=>new{usage=(int)f.Usage,usageIndex=(int)f.UsageIndex,type=(int)f.Type,stream=(int)f.Stream,offset=check.Vb+BitConverter.ToInt32(output,h+20+4*f.Stream)+f.Offset,stride=(int)output[h+32+f.Stream]}),
                palette=check.BoneTables[BitConverter.ToUInt16(output,h+14)].Select(i=>check.BoneNames[i])};
        }
        var snapshot=new{schema=1,modelToMm=1000,sourcePath=Path.GetFullPath(job.Output),sha256=hash,exportAuditOnly=true,
            levels=new[]{new{id=0,meshes=Enumerable.Range(check.Lod0MeshIndex,check.Lod0MeshCount).Select(MeshSnapshot)}},tables=new{Bones=check.BoneNames,Materials=check.MatNames,Attributes=check.AttrNames}};
        Aether.IO.AtomicFile.WriteAllText(Path.Combine(Path.GetDirectoryName(job.Report)!,"native-snapshot.json"),JsonSerializer.Serialize(snapshot,Json));
        var report=new{status="analyzed-native-model",lodProfile="LOD0_ONLY",analyzedShapeVertices,legacyShapePositionFallback=false,submeshIndexRangesOrdered=true,splitSubmeshOrigins=rangeOrigins,movementMethod=generatedField?"V5 generated movement and AF surface supports":"Final fitted vertices: reconstructed source positions, exact selected AF body addresses, preserved garment influences and shared packed contact weights",sourceSha256=job.SourceSha256,outputSha256=hash,outputBytes=output.Length,inputHashes,shapes=check.Shapes.Keys.ToArray(),attributes=check.AttrNames,
            vertexCompaction,movementPacking=new{convertedGroups=job.Movement?.Count??0,finalVertexGroups=groups.Count,garmentInfluenceReducedGroups=movementPacking.Count(p=>p.Reduced),maximumGarmentMassError=movementPacking.Max(p=>p.MassError)},
            readback=new{checkedCorners,maximumPositionErrorMm=positionError,maximumNormalVectorError=normalError,maximumSkinUvChannelError=skinUvError,maximumSkinColourError=skinColourError,skinUvChannelsVerified=true,skinColoursVerified=true,weightsAndSubmeshMasksVerified=true},
            faceOrder=emitted.Chunk(3).Select(c=>new{mesh=c[0].Mesh,face=c[0].Face})};
        Aether.IO.AtomicFile.WriteAllText(job.Report,JsonSerializer.Serialize(report,Json));return report;
    }
}
