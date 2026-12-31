using Proteus.Services;
using static Aetherform.Geometry.AnalyzedWriter;

namespace Aetherform.Geometry;

// Keep native shape and variant ownership. Only automatic glove/boot
// visibility is defined on the replacement chart.
internal sealed class EquippedSkin
{
    private readonly Dictionary<int,string[]> names=new();
    private readonly Dictionary<int,uint[]> expected=new();
    private static string[] Bands(string slot)=>slot switch {
        "_top"=>["atr_ude","atr_hij"],
        "_dwn"=>["atr_hiz","atr_sne"],
        "_glv"=>["atr_arm"],
        "_sho"=>["atr_leg"],
        _=>throw new InvalidDataException("No AF visibility bands for "+slot)
    };

    internal byte[] Prepare(byte[] bytes, Draw[] draws)
    {
        foreach(var draw in draws)
        {
            if(draw.Coverage is null)
            {
                if(draw.Faces.Any(x=>x.Band!=-1))throw new InvalidDataException("Band on unpartitioned draw");
                continue;
            }
            string[] bits=Bands(draw.Coverage);
            int length=bits.Length==1 && draw.Faces.All(x=>x.Band==0) ? 1 : bits.Length+1;
            if(!draw.Skin||draw.Faces.Any(x=>x.Band< -1||x.Band>bits.Length)||
               !draw.Faces.Where(x=>x.Band>=0).Select(x=>x.Band).Distinct().Order().SequenceEqual(Enumerable.Range(0,length)))
                throw new InvalidDataException("Missing AF skin region");
            names.Add(draw.Mesh,bits);
            foreach(var attr in bits)
            {
                var model=SecondSkinWriter.Parse(bytes);
                if(!model.AttrNames.Contains(attr))
                    bytes=ModelAttributeWriter.AddAttribute(bytes,attr,Array.Empty<(int,int)>());
            }
        }
        return bytes;
    }

    internal (int Domain,int Slot,Face[] Faces)[] Split(Draw draw,
        (int Domain,int Slot,Face[] Faces)[] original, int start,
        SecondSkinWriter.Source source,byte[] model)
    {
        int mesh=draw.Mesh;
        var flags=names[mesh].Select(name=>Array.IndexOf(source.AttrNames,name)).ToArray();
        if(flags.Any(i=>i<0||i>=32))throw new InvalidDataException("Missing AF attribute");
        var masks=flags.Select(bit=>1u<<bit).Prepend(0u).ToArray();
        var clear=~masks.Aggregate(0u,(a,b)=>a|b);
        var spans=new List<(int Id,uint Mask,Face[] Faces)>();
        foreach(var group in original)
        {
            if(group.Domain<start)throw new InvalidDataException("Missing skin submesh");
            uint inherited=BitConverter.ToUInt32(model,source.SubmeshStart+group.Domain*16+8);
            if(group.Faces.Length==0)spans.Add((group.Domain,inherited,[]));
            foreach(var span in group.Faces.GroupBy(f=>f.Band))
            {
                uint mask=span.Key<0?inherited:(inherited&clear)|masks[span.Key];
                spans.Add((group.Domain,mask,span.ToArray()));
            }
        }
        // A face with a shape key must be addressable by a 16-bit native
        // occurrence. Keep its range ahead of unshaped geometry.
        var ordered=spans.OrderByDescending(s=>s.Faces.Any(f=>f.Shaped))
            .ThenBy(s=>s.Faces.Count(f=>!f.Shaped)).ToArray();
        if(Array.FindLastIndex(ordered.SelectMany(s=>s.Faces).ToArray(),f=>f.Shaped)>21844)
            ordered=ordered.SelectMany(s=>s.Faces.GroupBy(f=>f.Shaped)
                .Select(g=>(s.Id,s.Mask,Faces:g.ToArray())).DefaultIfEmpty(s))
                .OrderByDescending(s=>s.Faces.Any(f=>f.Shaped)).ToArray();
        expected.Add(mesh,ordered.Select(s=>s.Mask).ToArray());
        return ordered.Select((s,i)=>(s.Id,i,s.Faces)).ToArray();
    }

    internal byte[] Apply(byte[] expanded)
    {
        if(expected.Count==0)return expanded;
        var model=SecondSkinWriter.Parse(expanded);
        foreach(var (mesh,masks) in expected)
        {
            int pos=model.MeshStart+mesh*36,start=BitConverter.ToUInt16(expanded,pos+10);
            if(BitConverter.ToUInt16(expanded,pos+12)!=masks.Length)
                throw new InvalidDataException("Wrong number of coverage masks");
            for(int i=0;i<masks.Length;i++)
                BitConverter.TryWriteBytes(expanded.AsSpan(model.SubmeshStart+16*(start+i)+8),masks[i]);
        }
        return expanded;
    }

    internal uint Expected(int mesh,int range,uint inherited)=>
        expected.TryGetValue(mesh,out var masks)?masks[range]:inherited;
}
