using Aetherform.Geometry;
using Proteus.Services;
using System.Text.Json;

namespace Aetherform.Geometry;

public static class ShapeModel
{

    internal sealed record Description(string Material,string[] Bones,Dictionary<string,float[]> Bounds);
    public static byte[] Build(byte[] raw,string dir)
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
        byte[] Get(string name)=>File.ReadAllBytes(Path.Combine(dir,name));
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
        return result;
    }
}
