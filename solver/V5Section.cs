using System.Numerics;
using System.Text.Json;
using Proteus.Services;
using static Aetherform.Geometry.SkinCoverage;

namespace Aetherform.Geometry;

// Add one missing AF slot to a saved V5 LOD0 garment.
// The caller supplies the fitting shell, in AF corner order. The bare AF
// model is the source of the vertex layout and shader channels. Visibility
// bands come from the actual equip boundaries, never the template masks.
internal static class V5Section
{
    private sealed record Request(
        int[][] Faces,float[][] X,float[][] N,float[][] Uv,string[] Names,int[][] Weights,
        int[] Parent,double[][][] Bary,int[] Counts,string Slot);
    static void Require(bool condition,string why)
    {
        if(!condition)throw new InvalidDataException(why);
    }
    static ushort U(byte[] b,int i)=>BitConverter.ToUInt16(b,i);
    static int I(byte[] b,int i)=>BitConverter.ToInt32(b,i);
    static void Word(byte[] b,int at,int v)=>BitConverter.TryWriteBytes(b.AsSpan(at),checked((ushort)v));
    static void Integer(byte[] b,int at,int v)=>BitConverter.TryWriteBytes(b.AsSpan(at),v);
    static int Start(SecondSkinWriter.Source src,int draw)=>src.MeshStart+36*draw;
    static Vector3 V(float[] a)=>new(a[0],a[1],a[2]);

    static byte[] Reserve(byte[] bytes,byte[] declaration,byte[] strides,int mat,int palette,uint[] masks)
    {
        var src=SecondSkinWriter.Parse(bytes);
        int count=src.MeshCount,sub=U(bytes,src.Mh+8);
        Require(bytes[64]==1&&src.Lod0MeshIndex==0&&src.Lod0MeshCount==count&&U(bytes,12)==count,"Expected saved LOD0 model");
        Require(src.DeclEnd==0x44+136*count&&I(bytes,4)==136*count,"Incompatible declaration layout");
        var header=(byte[])bytes.Clone();
        var mesh=new byte[36];
        Word(mesh,8,mat);Word(mesh,10,sub);Word(mesh,12,masks.Length);Word(mesh,14,palette);
        // There are no old shape records referencing this mesh.
        Integer(mesh,16,I(bytes,52)/2+2);
        strides.CopyTo(mesh,32);
        var ranges=new byte[16*masks.Length];
        for(int i=0;i<masks.Length;i++)
        {
            BitConverter.TryWriteBytes(ranges.AsSpan(i*16+8),masks[i]);
            // Ask the normal stream writer to populate the palette map.
            Word(ranges,i*16+14,1);
        }
        int extra=mesh.Length+ranges.Length,delta=extra+declaration.Length;
        Word(header,12,count+1);Word(header,src.Mh+4,count+1);Word(header,src.Mh+8,sub+masks.Length);
        Integer(header,4,I(bytes,4)+declaration.Length);
        Integer(header,8,I(bytes,8)+extra);
        Word(header,src.LodStart+2,count+1);
        for(int l=0;l<3;l++)
        {
            var at=src.LodStart+l*60;
            foreach(int offset in new[]{0,12,16,20,24})
                if(U(bytes,at+offset)==count)Word(header,at+offset,count+1);
        }
        ModelAttributeWriter.ShiftOffsets(header,src.LodStart,delta,-1);
        return ModelAttributeWriter.Splice(header,[(src.DeclEnd,declaration),(Start(src,count),mesh),(src.SubmeshStart+16*sub,ranges)]);
    }

    internal static byte[] Append(string section,string slot,byte[] original,byte[] body,bool embedded=false)
    {
        var job=JsonSerializer.Deserialize<Request>(File.ReadAllBytes(section))
            ?? throw new InvalidDataException("Missing AF coverage request");
        Require(slot==job.Slot,"AF coverage slot mismatch");
        var donor=SecondSkinWriter.Parse(body);
        var src=SecondSkinWriter.Parse(original);
        var chart=new NativeSkinChart(body);
        var layout=new SkinVertexFormat(body,chart);
        int h=Start(donor,chart.Mesh);
        int donorStart=U(body,h+10),donorCount=U(body,h+12);
        Require(job.Parent.Length==job.Faces.Length && job.Bary.Length==job.Faces.Length &&
                job.Parent.Distinct().Order().SequenceEqual(Enumerable.Range(0,chart.Render.Length)) &&
                donorCount>0,"Body topology mismatch");
        int newMesh=src.MeshCount;
        var material=donor.MatNames[U(body,h+8)];
        if(!embedded)
            for(int j=0;j<newMesh;j++)Require(!src.MatNames[U(original,Start(src,j)+8)].Contains("b0001",StringComparison.OrdinalIgnoreCase),"Skin draw already exists");
        var edits=original;
        string[] names=job.Slot switch {
            "_top"=>["atr_ude","atr_hij"], "_dwn"=>["atr_hiz","atr_sne"],
            "_glv"=>job.Counts.Length==1?[]:["atr_arm"],
            "_sho"=>job.Counts.Length==1?[]:["atr_leg"],
            _=>throw new InvalidDataException("Unknown AF region")
        };
        Require(job.Counts.Length==names.Length+1 && job.Counts.All(n=>n>0) && job.Counts.Sum()==job.Faces.Length,
            "Incomplete band partition");
        foreach(var attr in names)
        {
            if(!src.AttrNames.Contains(attr))edits=ModelAttributeWriter.AddAttribute(edits,attr,Array.Empty<(int,int)>());
        }
        // Reuse a palette with headroom. Add only missing names to it.
        int paletteHit=Enumerable.Range(0,newMesh).OrderBy(j=>src.BoneTables[U(original,Start(src,j)+14)].Length).First();
        var needed=job.Names.Where((name,i)=>job.Weights.Any(w=>w[i]>0)).ToArray();
        edits=SkinDrawBindings.Add(edits,body,material,new Dictionary<int,string[]>{{paletteHit,needed}},new HashSet<int>());
        var mapped=SecondSkinWriter.Parse(edits);
        uint Map(string name)
        {
            int bit=Array.IndexOf(mapped.AttrNames,name);
            Require(bit is >=0 and <32,"Unmapped skin attribute");
            return 1u<<bit;
        }
        uint[] masks=[0,..names.Select(Map)];
        var ranges=new (int First,int Count)[masks.Length];
        for(int i=0;i<ranges.Length;i++)
        {
            ranges[i]=(job.Counts.Take(i).Sum()*3,job.Counts[i]*3);
        }
        Require(ranges.Sum(x=>x.Count)==job.Faces.Length*3,"Incomplete donor ranges");
        int paletteIndex=U(edits,Start(mapped,paletteHit)+14);
        var palette=mapped.BoneTables[paletteIndex].Select((bone,i)=>(bone,i)).ToDictionary(z=>mapped.BoneNames[z.bone],z=>checked((byte)z.i));
        var rows=new List<byte[]>();
        var ids=new Dictionary<(int body,int origin),ushort>();
        var indices=new List<ushort>();
        for(int f=0;f<job.Faces.Length;f++)for(int k=0;k<3;k++)
        {
            int p=job.Faces[f][k];
            int face=job.Parent[f];
            var bc=job.Bary[f][k];
            Require(bc.Length==3 && Math.Abs(bc.Sum()-1)<1e-6 && bc.Min()>=-1e-7,"Skin barycentric address");
            int corner=Array.IndexOf(bc,bc.Max());
            int v=bc[corner]>.99999999 ? chart.RenderCorners[3*face+corner] : -1;
            if(!ids.TryGetValue((v,p),out var id))
            {
                Point bary=new(bc[1],bc[2]);
                var basis=chart.Evaluate(face,bary);
                Point uv=new(job.Uv[p][0],job.Uv[p][1]);
                Require(Math.Abs(uv.X-basis.RenderUV.X)<.001&&Math.Abs(uv.Y-basis.RenderUV.Y)<.001,"Foreign body UV");
                Require(job.Weights[p].Sum()==255,"Invalid skin mass");
                var weights=job.Weights[p].Select((mass,i)=>new NativeSkinChart.Influence(job.Names[i],checked((byte)mass)))
                    .Where(x=>x.Weight>0).OrderByDescending(x=>x.Weight).ToArray();
                var skin=new NativeSkinChart.Payload(V(job.X[p]),Vector3.Normalize(V(job.N[p])),uv,weights);
                id=checked((ushort)rows.Count);
                rows.Add(layout.Encode(face,bary,skin,palette));
                ids.Add((v,p),id);
            }
            indices.Add(id);
        }
        int mat=mapped.MatNames.IndexOf(material);
        Require(mat>=0&&mat<10,"Native material limit");
        byte[] extended=Reserve(edits,layout.Declaration,layout.Strides,mat,paletteIndex,masks);
        var draw=new LodMeshWriter.Draw(newMesh,rows.Count,layout.Streams(rows),indices.ToArray(),ranges,
            new Dictionary<string,(ushort Base,ushort Replace)[]>(),layout.Declaration,layout.Strides);
        var output=LodMeshWriter.Replace(extended,[draw]);
        var check=SecondSkinWriter.Parse(output);
        Require(check.MeshCount==newMesh+1&&check.Lod0MeshCount==check.MeshCount,"Missing new draw");
        Require(check.Shapes.Keys.ToHashSet().SetEquals(src.Shapes.Keys),"Changed shape set");
        Require(check.AttrNames.Take(src.AttrNames.Length).SequenceEqual(src.AttrNames),"Changed attributes");
        for(int i=0;i<newMesh;i++)
        {
            int a=Start(src,i),b=Start(check,i);
            Require(original.AsSpan(a,36).SequenceEqual(output.AsSpan(b,36)),"Clothing header changed");
            Require(original.AsSpan(68+136*i,136).SequenceEqual(output.AsSpan(68+136*i,136)),"Clothing stream layout changed");
            Require(src.MatNames[U(original,a+8)]==check.MatNames[U(output,b+8)],"Clothing material changed");
            var before=src.BoneTables[U(original,a+14)];var after=check.BoneTables[U(output,b+14)];
            Require(before.SequenceEqual(after.Take(before.Length)),"Clothing palette changed");
        }
        Require(original.AsSpan(src.Vb,I(original,40)).SequenceEqual(output.AsSpan(check.Vb,I(original,40))),"Changed clothing vertices");
        Require(original.AsSpan(src.Ib,I(original,52)).SequenceEqual(output.AsSpan(check.Ib,I(original,52))),"Changed clothing indices");
        int last=Start(check,newMesh);
        Require(I(output,last+4)==3*job.Faces.Length&&check.MatNames[U(output,last+8)]==material,"Wrong skin section");
        Require(U(output,last+12)==ranges.Length,"Wrong number of visibility bands");
        for(int i=0;i<ranges.Length;i++)
        {
            int at=check.SubmeshStart+16*(U(output,last+10)+i);
            Require(BitConverter.ToUInt32(output,at+8)==masks[i] &&
                I(output,at)==I(output,last+16)+ranges[i].First &&
                I(output,at+4)==ranges[i].Count,"Wrong saved skin visibility or band range");
        }
        return output;
    }
}
