using System.Buffers.Binary;
using Proteus.Services;

namespace Aetherform.Geometry;

// Replace only LOD0 draw buffers. Shape entries refer to index occurrences in
// a draw, so callers supply the new occurrences for every edited shape mesh.
internal static class LodMeshWriter
{
    internal sealed record Draw(int Mesh, int Vertices, byte[][] Streams, ushort[] Indices,
        (int First,int Count)[] Submeshes,
        IReadOnlyDictionary<string,(ushort Base,ushort Replace)[]> Shapes, byte[]? Declaration=null,byte[]? Strides=null);

    private static int U(byte[] b,int at)=>BinaryPrimitives.ReadUInt16LittleEndian(b.AsSpan(at));
    private static int I(byte[] b,int at)=>BinaryPrimitives.ReadInt32LittleEndian(b.AsSpan(at));
    private static void U(byte[] b,int at,int value)=>BinaryPrimitives.WriteUInt16LittleEndian(b.AsSpan(at),checked((ushort)value));
    private static void I(byte[] b,int at,int value)=>BinaryPrimitives.WriteInt32LittleEndian(b.AsSpan(at),value);

    // Duplicate only the submesh descriptors required for separate shaped
    // and unshaped ranges. Replace writes the new ranges and bone maps.
    internal static byte[] ExpandRanges(byte[] mdl, Dictionary<int,int[]> origins)
    {
        if (origins.Count == 0) return mdl;
        var src = SecondSkinWriter.Parse(mdl);
        int count = U(mdl, src.Mh+8), cursor = 0;
        var meta = (byte[])mdl.Clone();
        using var table = new MemoryStream();
        foreach (var mesh in Enumerable.Range(0,U(mdl,src.Mh+4))
                     .Where(i => U(mdl,src.MeshStart+36*i+12)>0)
                     .OrderBy(i => U(mdl,src.MeshStart+36*i+10)))
        {
            int h = src.MeshStart+36*mesh, start = U(mdl,h+10), length = U(mdl,h+12);
            if (start < cursor || start+length > count)
                throw new InvalidDataException("Overlapping native submesh ranges");
            table.Write(mdl,src.SubmeshStart+16*cursor,16*(start-cursor));
            U(meta,h+10,checked((int)table.Length/16));
            if (origins.TryGetValue(mesh,out var owners))
            {
                if (!owners.Distinct().Order().SequenceEqual(Enumerable.Range(0,length)))
                    throw new InvalidDataException("Incomplete split submesh coverage");
                U(meta,h+12,owners.Length);
                foreach (int owner in owners)
                    table.Write(mdl,src.SubmeshStart+16*(start+owner),16);
            }
            else table.Write(mdl,src.SubmeshStart+16*start,16*length);
            cursor = start+length;
        }
        table.Write(mdl,src.SubmeshStart+16*cursor,16*(count-cursor));
        int delta = checked((int)table.Length-16*count);
        U(meta,src.Mh+8,count+delta/16);
        I(meta,8,I(mdl,8)+delta);
        ModelAttributeWriter.ShiftOffsets(meta,src.LodStart,delta,-1);
        using var output = new MemoryStream(mdl.Length+delta);
        output.Write(meta,0,src.SubmeshStart);
        table.WriteTo(output);
        int tail = src.SubmeshStart+16*count;
        output.Write(meta,tail,meta.Length-tail);
        return output.ToArray();
    }

    internal static byte[] Replace(byte[] mdl,IReadOnlyList<Draw> draws)
    {
        if(draws.Count==0) return mdl;
        var src=SecondSkinWriter.Parse(mdl);
        var meta=(byte[])mdl.Clone();
        int vSize=I(mdl,40),iSize=I(mdl,52);
        var byOld=new Dictionary<int,(int First,Draw Draw)>();
        using var vertices=new MemoryStream();
        using var indices=new MemoryStream();
        using var indexWriter=new BinaryWriter(indices,System.Text.Encoding.UTF8,true);
        foreach(var d in draws)
        {
            if(d.Mesh<src.Lod0MeshIndex || d.Mesh>=src.Lod0MeshIndex+src.Lod0MeshCount ||
                d.Streams.Length!=3 || d.Indices.Length%3!=0 || d.Indices.Any(i=>i>=d.Vertices))
                throw new InvalidDataException("Invalid replacement draw.");
            int h=src.MeshStart+36*d.Mesh,old=I(mdl,h+16);
            while((iSize+indices.Length)%4!=0) indices.WriteByte(0);
            int first=checked((iSize+(int)indices.Length)/2);
            byOld.Add(old,(first,d));
            U(meta,h,d.Vertices); I(meta,h+4,d.Indices.Length); I(meta,h+16,first);
            foreach(ushort i in d.Indices) indexWriter.Write(i);
            if(d.Declaration!=null)
            {
                if(d.Declaration.Length!=136 || d.Strides?.Length!=4) throw new InvalidDataException("Invalid replacement declaration.");
                d.Declaration.CopyTo(meta,0x44+136*d.Mesh); d.Strides.CopyTo(meta,h+32);
            }
            for(int s=0;s<3;s++)
            {
                if(d.Streams[s].Length!=d.Vertices*meta[h+32+s]) throw new InvalidDataException("Invalid vertex stream length.");
                if(d.Streams[s].Length==0) continue;
                while((vSize+vertices.Length)%4!=0) vertices.WriteByte(0);
                I(meta,h+20+4*s,checked(vSize+(int)vertices.Length));
                vertices.Write(d.Streams[s]);
            }
            if(d.Submeshes.Length!=U(mdl,h+12)) throw new InvalidDataException("Submesh count changed.");
            int sub=U(mdl,h+10);
            for(int j=0;j<d.Submeshes.Length;j++)
            {
                var (start,count)=d.Submeshes[j];
                if(start<0 || count<0 || start>d.Indices.Length-count || count%3!=0)
                    throw new InvalidDataException("Submesh exceeds its replacement draw.");
                int sh=src.SubmeshStart+16*(sub+j);
                I(meta,sh,first+start); I(meta,sh+4,count);
            }
        }
        int dv=checked((int)vertices.Length),di=checked((int)indices.Length);
        int ve=src.Vb+vSize,ie=src.Ib+iSize;
        if(ve>src.Ib) throw new InvalidDataException("Overlapping LOD0 vertex and index buffers.");
        I(meta,40,vSize+dv); I(meta,52,iSize+di);
        I(meta,src.LodStart+44,vSize+dv); I(meta,src.LodStart+48,iSize+di);
        for(int lod=0;lod<mdl[64];lod++)
        foreach(int at in new[]{16+4*lod,28+4*lod,src.LodStart+60*lod+52,src.LodStart+60*lod+56})
        {
            int value=I(mdl,at);
            I(meta,at,value+(value>=ve?dv:0)+(value>=ie?di:0));
        }

        int shapes=U(mdl,src.Mh+16),meshes=U(mdl,src.Mh+18),values=U(mdl,src.Mh+20);
        int meshTable=src.ShapeBlock+16*shapes,valueTable=meshTable+12*meshes;
        var edits=new Dictionary<int,(int Mesh,(ushort Base,ushort Replace)[] Values)>();
        var consumed=new HashSet<(int,string)>();
        for(int i=0;i<shapes;i++)
        {
            int shape=src.ShapeBlock+16*i;
            int offset=src.StrBlock+I(mdl,shape);
            string name=System.Text.Encoding.UTF8.GetString(mdl,offset,Array.IndexOf(mdl,(byte)0,offset)-offset);
            int start=U(mdl,shape+4),count=U(mdl,shape+10);
            for(int j=start;j<start+count;j++)
            {
                if(!byOld.TryGetValue(I(mdl,meshTable+12*j),out var edited)) continue;
                if(!edited.Draw.Shapes.TryGetValue(name,out var replacement))
                    throw new InvalidDataException($"Missing replacement for {name} on mesh {edited.Draw.Mesh}.");
                if(replacement.Any(v=>v.Base>=edited.Draw.Indices.Length || v.Replace>=edited.Draw.Vertices))
                    throw new InvalidDataException("Invalid shape vertex.");
                edits.Add(j,(edited.First,replacement));
                consumed.Add((edited.Draw.Mesh,name));
            }
        }
        if(draws.Any(d=>d.Shapes.Keys.Any(name=>!consumed.Contains((d.Mesh,name)))))
            throw new InvalidDataException("Unmatched shape entry.");
        // The header counts shape entries across all draws and LODs, including untouched ones.
        long requiredValues=Enumerable.Range(0,meshes).Sum(j=>edits.TryGetValue(j,out var entry)
            ? entry.Values.LongLength : (long)I(mdl,meshTable+12*j+4));
        if(requiredValues>ushort.MaxValue)
            throw new InvalidDataException($"Refit exceeds the native shape table limit. Requires {requiredValues} entries, maximum {ushort.MaxValue}.");
        using var shapeValues=new MemoryStream();
        using var sw=new BinaryWriter(shapeValues,System.Text.Encoding.UTF8,true);
        for(int j=0;j<meshes;j++)
        {
            int sh=meshTable+12*j;
            I(meta,sh+8,checked((int)shapeValues.Length/4));
            if(edits.TryGetValue(j,out var edit))
            {
                I(meta,sh,edit.Mesh); I(meta,sh+4,edit.Values.Length);
                foreach(var (a,b) in edit.Values){sw.Write(a);sw.Write(b);}
            }
            else shapeValues.Write(mdl,valueTable+4*I(mdl,sh+8),4*I(mdl,sh+4));
        }
        int mapAt=valueTable+4*values,mapBytes=I(mdl,mapAt);
        using var addedMap=new MemoryStream();using var bm=new BinaryWriter(addedMap,System.Text.Encoding.UTF8,true);
        foreach(var d in draws.Where(d=>d.Declaration!=null))
        {
            int h=src.MeshStart+36*d.Mesh,sub=U(mdl,h+10),palette=U(mdl,h+14);
            int Find(int usage)=>Enumerable.Range(0,17).Select(i=>8*i).First(i=>d.Declaration![i]!=255 && d.Declaration[i+3]==usage);
            int we=Find(1),be=Find(2);byte[] decl=d.Declaration!;
            int width=decl[we+2]==17?8:4;
            for(int j=0;j<d.Submeshes.Length;j++)
            {
                var (start,count)=d.Submeshes[j];var sh=src.SubmeshStart+16*(sub+j);
                if(U(mdl,sh+14)==0) continue;
                var verticesUsed=d.Indices.AsSpan(start,count).ToArray().ToHashSet();
                foreach(var variant in d.Shapes.Values)
                    foreach(var (slot,v) in variant) if(slot>=start && slot<start+count) verticesUsed.Add(v);
                var bones=new SortedSet<ushort>();
                foreach(ushort v in verticesUsed)
                for(int k=0;k<width;k++)
                {
                    int ws=decl[we],bs=decl[be];
                    if(d.Streams[ws][v*d.Strides![ws]+decl[we+1]+k]==0) continue;
                    int local=d.Streams[bs][v*d.Strides[bs]+decl[be+1]+k];
                    bones.Add(src.BoneTables[palette][local]);
                }
                U(meta,sh+12,(mapBytes+(int)addedMap.Length)/2);
                U(meta,sh+14,bones.Count);
                foreach(ushort b in bones) bm.Write(b);
            }
        }
        I(meta,mapAt,mapBytes+(int)addedMap.Length);
        int delta=checked((int)(shapeValues.Length+addedMap.Length)-4*values);
        U(meta,src.Mh+20,checked((int)shapeValues.Length/4));
        I(meta,8,I(meta,8)+delta);
        ModelAttributeWriter.ShiftOffsets(meta,src.LodStart,delta,-1);
        using var output=new MemoryStream(checked(mdl.Length+dv+di+delta));
        output.Write(meta,0,valueTable);shapeValues.WriteTo(output);
        int tail=valueTable+4*values;
        int endMap=mapAt+4+mapBytes;
        output.Write(meta,tail,endMap-tail);addedMap.WriteTo(output);
        output.Write(meta,endMap,ve-endMap);vertices.WriteTo(output);
        output.Write(meta,ve,ie-ve);indices.WriteTo(output);
        output.Write(meta,ie,meta.Length-ie);
        return output.ToArray();
    }
}
