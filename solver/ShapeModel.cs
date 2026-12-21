using Aetherform.Geometry;
using Proteus.Services;
using System.Text.Json;

namespace Aetherform.Geometry;

public static class ShapeModel
{

    internal sealed record Description(string Material,string[] Bones,Dictionary<string,float[]> Bounds);
    public static byte[] Build(byte[] raw,string dir,bool visibleLegs=false,bool visibleArms=false)
    {
        var Bounds=new Dictionary<string,byte[]>();
        var desc=JsonSerializer.Deserialize<Description>(File.ReadAllBytes(Path.Combine(dir,"layout.json")))!;
        foreach(var (key,box) in desc.Bounds)
        {
            if(box.Length!=8 || !box.All(float.IsFinite))throw new InvalidDataException(key);
            Bounds.Add(key,box.SelectMany(BitConverter.GetBytes).ToArray());
        }

        var body=SkinDrawBindings.Add(raw,raw,desc.Material,new Dictionary<int,string[]>{{0,desc.Bones}},extraBounds:Bounds);
        var src=SecondSkinWriter.Parse(body);
        int h=src.MeshStart;
        if(src.Lod0MeshCount!=1||src.Lod0MeshIndex!=0||body[h+32]!=20||body[h+33]!=24)
            throw new InvalidDataException("Expected stock c0101 e0000 top");
        var decl=body.AsSpan(0x44,136).ToArray();
        if(decl[9]!=12||decl[17]!=16||decl[10]!=5||decl[18]!=5)throw new InvalidDataException("Unexpected bone fields");
        decl[10]=decl[18]=17;decl[17]=20;
        var palette=src.BoneTables[BitConverter.ToUInt16(body,h+14)].Select(i=>src.BoneNames[i]).ToList();
        var map=desc.Bones.Select(n=>checked((byte)palette.IndexOf(n))).ToArray();
        byte[] Get(string name)=>File.ReadAllBytes(Path.Combine(dir,visibleLegs||visibleArms?"visible-"+name:name));
        var stream=Get("positions.bin");
        int count=stream.Length/28;
        for(int i=0;i<count;i++)
        {
            int sum=0;
            for(int k=0;k<8;k++){
                sum+=stream[28*i+12+k];
                int j=28*i+20+k;
                stream[j]=map[stream[j]];
            }
            if(sum!=255)throw new InvalidDataException("Weight sum");
        }
        var indices=System.Runtime.InteropServices.MemoryMarshal.Cast<byte,ushort>(Get("indices.bin").AsSpan()).ToArray();
        var ranges=new (int,int)[BitConverter.ToUInt16(body,h+12)];
        ranges[0]=(0,indices.Length);
        for(int i=1;i<ranges.Length;i++)ranges[i]=(indices.Length,0);
        if(visibleLegs||visibleArms)
        {
            var counts=Get("counts.bin");
            if(counts.Length!=12||ranges.Length<3||count>ushort.MaxValue)throw new InvalidDataException("Skin visibility layout");
            int start=0;
            for(int i=0;i<3;i++)
            {
                int size=BitConverter.ToInt32(counts,i*4);
                if(size<=0||size%3!=0)throw new InvalidDataException("Skin visibility range");
                ranges[i]=(start,size);
                start=checked(start+size);
            }
            if(start!=indices.Length)throw new InvalidDataException("Skin index count");
        }
        var draw=new LodMeshWriter.Draw(0,count,[stream,Get("attributes.bin"),[]],indices,ranges,
            new Dictionary<string,(ushort,ushort)[]>(),decl,[28,24,0,body[h+35]]);
        var result=LodMeshWriter.Replace(body,[draw]);
        if(ModelLodTrimmer.LodCount(result)>1)
            result=ModelLodTrimmer.KeepLod0(result,out var refusal)??throw new InvalidDataException(refusal);
        var parsed=SecondSkinWriter.Parse(result);
        if(ModelLodTrimmer.LodCount(result)!=1||parsed.Lod0MeshCount!=1)throw new InvalidDataException("Invalid shape draw");
        // The original torso's first visibility flag must not hide the entire new draw.
        int first=BitConverter.ToUInt16(result,parsed.MeshStart+10);
        Array.Clear(result,parsed.SubmeshStart+16*first+8,4);
        if(visibleArms)
        {
            int ArmMask(string name)
            {
                for(int i=0;i<3;i++)
                {
                    int at=parsed.DeclEnd+8+BitConverter.ToInt32(result,parsed.MeshStart+36+4*i);
                    if(System.Text.Encoding.ASCII.GetString(result,at,7)==name)return 1<<i;
                }
                throw new InvalidDataException("Missing sleeve attribute "+name);
            }
            int upper=ArmMask("atr_ude"), lower=ArmMask("atr_hij");
            for(int i=0;i<ranges.Length;i++)
                BitConverter.GetBytes(i==1?upper:i==2?lower:0).CopyTo(result,parsed.SubmeshStart+16*(first+i)+8);
        }
        if(visibleLegs)
        {
            // The stock torso template has three seven-character attribute
            // names. Reuse its slots without changing the string offsets.
            int table=parsed.MeshStart+36;
            int names=parsed.DeclEnd+8;
            if(BitConverter.ToUInt16(result,parsed.Mh+6)!=3)throw new InvalidDataException("Unexpected leg template");
            for(int i=0;i<3;i++)
            {
                int at=names+BitConverter.ToInt32(result,table+4*i);
                var old=System.Text.Encoding.ASCII.GetString(result,at,7);
                if(old is not ("atr_nek" or "atr_hij" or "atr_ude"))throw new InvalidDataException("Unexpected template attribute "+old);
                if(i<2)System.Text.Encoding.ASCII.GetBytes(i==0?"atr_hiz":"atr_sne").CopyTo(result,at);
            }
            for(int i=0;i<ranges.Length;i++)
                BitConverter.GetBytes(i==1?1:i==2?2:0).CopyTo(result,parsed.SubmeshStart+16*(first+i)+8);
        }
        var hair=Path.Combine(dir,"..","hair","_dwn");
        return Path.GetFileName(dir)=="_dwn"&&Directory.Exists(hair)?AddHair(result,hair):result;
    }

    // A separate material draw uses the skin's palette, with its own UV chart.
    internal static byte[] AddHair(byte[] model,string dir)
    {
        var src=SecondSkinWriter.Parse(model);
        int Read(int at)=>BitConverter.ToUInt16(model,at);
        void Short(int at,int value)=>BitConverter.GetBytes(checked((ushort)value)).CopyTo(model,at);
        void Grow(int at,int value)=>BitConverter.GetBytes(BitConverter.ToInt32(model,at)+value).CopyTo(model,at);
        if(Read(12)!=1||Read(src.Mh+4)!=1||src.Lod0MeshCount!=1)throw new InvalidDataException("Expected one body draw");
        int parts=Read(src.Mh+8);
        var mesh=model.AsSpan(src.MeshStart,36).ToArray();
        BitConverter.GetBytes((ushort)parts).CopyTo(mesh,10);
        BitConverter.GetBytes((ushort)1).CopyTo(mesh,12);
        // Unique temporary index offset for the draw writer's shape lookup.
        BitConverter.GetBytes(1).CopyTo(mesh,16);
        Short(12,2);Short(src.Mh+4,2);Short(src.Mh+8,parts+1);Short(src.LodStart+2,2);
        Grow(4,136);Grow(8,52);
        ModelAttributeWriter.ShiftOffsets(model,src.LodStart,188,-1);
        using var ms=new MemoryStream();
        int cursor=0;
        void Insert(int at,byte[] data){ms.Write(model,cursor,at-cursor);ms.Write(data);cursor=at;}
        Insert(src.DeclEnd,model.AsSpan(68,136).ToArray());
        Insert(src.MeshStart+36,mesh);
        Insert(src.SubmeshStart+16*parts,new byte[16]);
        ms.Write(model,cursor,model.Length-cursor);
        var desc=JsonSerializer.Deserialize<Description>(File.ReadAllBytes(Path.Combine(dir,"layout.json")))!;
        var body=SkinDrawBindings.Add(ms.ToArray(),ms.ToArray(),"/mt_c0201b0001_bibopube.mtrl",new Dictionary<int,string[]>{{1,desc.Bones}});
        var parsed=SecondSkinWriter.Parse(body);
        var palette=parsed.BoneTables[BitConverter.ToUInt16(body,parsed.MeshStart+36+14)].Select(i=>parsed.BoneNames[i]).ToList();
        var map=desc.Bones.Select(n=>checked((byte)palette.IndexOf(n))).ToArray();
        byte[] Get(string name)=>File.ReadAllBytes(Path.Combine(dir,name));
        var stream=Get("positions.bin");
        for(int j=0;j<stream.Length;j+=28)
            for(int k=j+20;k<j+28;k++)stream[k]=map[stream[k]];
        var indices=System.Runtime.InteropServices.MemoryMarshal.Cast<byte,ushort>(Get("indices.bin").AsSpan()).ToArray();
        var draw=new LodMeshWriter.Draw(1,stream.Length/28,[stream,Get("attributes.bin"),[]],indices,[(0,indices.Length)],
            new Dictionary<string,(ushort,ushort)[]>(),body.AsSpan(68,136).ToArray(),body.AsSpan(parsed.MeshStart+32,4).ToArray());
        var result=LodMeshWriter.Replace(body,[draw]);
        if(SecondSkinWriter.Parse(result).Lod0MeshCount!=2)throw new InvalidDataException("Missing body hair draw");
        return result;
    }
}
