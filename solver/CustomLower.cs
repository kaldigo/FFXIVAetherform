using System.Text.Json;

namespace Aetherform.Geometry;

// A baked reference is usable only with its matching reference surface.
// The recipe hash binds the unmodified game model, and the anchor binds the
// exact baked draw layout. No code or correspondence is read from the catalog.
public static class CustomLower
{
    public static object[] Prepare(string job, CustomFitBundle? bundle, byte[] original)
    {
        if(bundle?.Recipe.Default is not {} plan || bundle.Recipe.SourceKind!="vanilla" ||
           CustomFitRecipe.Hash(original)!=bundle.Recipe.SourceHash) return [];
        var anchors=new List<object>();
        var assembly=typeof(ShapeRefit).Assembly;
        foreach(var fit in plan.Baked.Where(x=>x.LegOptions.Length==0)
                    .DistinctBy(x=>(x.Mesh.Sha256,x.Morph?.Sha256)))
        {
            if(!fit.Targets.TryGetValue("_dwn",out var refs) || refs.Length!=1) continue;
            using var input=assembly.GetManifestResourceStream("Aetherform.anchor."+refs[0]+".npz");
            if(input==null) continue;
            var key="anchor"+anchors.Count;
            var path=Path.Combine(job,key);
            Aether.IO.AtomicFile.Write(path+".npz",output=>input.CopyTo(output));
            var model=CustomFitRecipe.ApplyFinished(original,fit,bundle.Asset);
            Aether.IO.AtomicFile.WriteAllBytes(path+".mdl",model);
            var snapshot=RuntimeSource.Inspect(path+".mdl",path);
            anchors.Add(new{key,snapshot,mesh=fit.Mesh.Sha256,reference=refs[0]});
        }
        return anchors.ToArray();
    }

    public static byte[] Finish(string job,string target)
    {
        var folder=Path.Combine(job,"output");
        using var doc=JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder,"custom.json")));
        var index=doc.RootElement.GetProperty("index").GetInt32();
        if(index<0) throw new InvalidDataException("Missing custom anchor");
        var src=File.ReadAllBytes(Path.Combine(job,"anchor"+index+".mdl"));
        var draws=new List<LodMeshWriter.Draw>();
        var extra=new Dictionary<int,string[]>();
        foreach(var j in doc.RootElement.GetProperty("draws").EnumerateArray())
        {
            int i=draws.Count;
            if(j.GetProperty("i").GetInt32()!=i) throw new InvalidDataException("Custom draw order changed");
            int count=j.GetProperty("vertices").GetInt32();
            var streams=new[]{0,1}.Select(k=>File.ReadAllBytes(Path.Combine(folder,$"fit.{i}.s{k}"))).Append(Array.Empty<byte>()).ToArray();
            var ids=j.GetProperty("indices").Deserialize<ushort[]>()!;
            if(count<1 || count>65535 || streams[0].Length!=count*28 || streams[1].Length%count!=0 ||
               ids.Length%3!=0 || ids.Any(x=>x>=count)) throw new InvalidDataException("Invalid custom draw");
            var shapes=new Dictionary<string,(ushort,ushort)[]>();
            if(j.TryGetProperty("shape",out var entries))
                shapes["shp_mom"]=entries.Deserialize<ushort[][]>()!.Select(x=>(x[0],x[1])).ToArray();
            var decl=src.AsSpan(68+136*i,136).ToArray();
            decl[10]=decl[18]=17;
            decl[17]=20;
            extra[i]=j.GetProperty("extra").Deserialize<string[]>()!;
            var stride=new byte[]{28,checked((byte)(streams[1].Length/count)),0,2};
            draws.Add(new(i,count,streams,ids,[(0,ids.Length)],shapes,decl,stride));
        }
        if(draws.Count!=5) throw new InvalidDataException("Unexpected custom lower layout");
        src=SkinDrawBindings.Add(src,File.ReadAllBytes(target),"/mt_c0201b0001_bibo.mtrl",extra,new HashSet<int>{4});
        byte[] result=LodMeshWriter.Replace(src,draws);
        string path=Path.Combine(folder,"fit.mdl");
        Aether.IO.AtomicFile.WriteAllBytes(path,result);
        string snapshot=RuntimeSource.Inspect(path,Path.Combine(folder,"readback"));
        using var check=JsonDocument.Parse(File.ReadAllBytes(snapshot));
        var meshes=check.RootElement.GetProperty("levels")[0].GetProperty("meshes");
        foreach(var d in draws)
        {
            var m=meshes[d.Mesh];
            int limit=m.GetProperty("palette").GetArrayLength();
            var fields=m.GetProperty("fields");
            for(int k=0;k<2;k++)
            {
                int offset=fields[k==0?0:3].GetProperty("offset").GetInt32();
                if(!result.AsSpan(offset,d.Streams[k].Length).SequenceEqual(d.Streams[k]))
                    throw new InvalidDataException("Custom stream changed on write");
            }
            if(!System.Runtime.InteropServices.MemoryMarshal.Cast<byte,ushort>(result.AsSpan(m.GetProperty("indexOffset").GetInt32(),d.Indices.Length*2)).SequenceEqual(d.Indices))
                throw new InvalidDataException("Custom indices changed on write");
            for(int i=0;i<d.Vertices;i++)
            {
                int sum=0;
                for(int k=0;k<8;k++)
                {
                    sum+=d.Streams[0][28*i+12+k];
                    if(d.Streams[0][28*i+20+k]>=limit) throw new InvalidDataException("Invalid custom palette");
                }
                if(sum!=255) throw new InvalidDataException("Invalid custom weights");
            }
        }
        return result;
    }
}
