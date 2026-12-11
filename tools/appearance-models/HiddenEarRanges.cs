using System.IO.Compression;
using System.Security.Cryptography;
using System.Text.Json;
using Penumbra.GameData.Files;

internal static class HiddenEarRanges
{
    internal static void Check(string catalogue,string nativeRoot,string report)
    {
        using var zip=ZipFile.OpenRead(catalogue);
        using var manifest=JsonDocument.Parse(zip.GetEntry("appearance.json")!.Open());
        var rows=new Dictionary<string,object>();
        foreach(var entry in manifest.RootElement.GetProperty("Models").EnumerateObject())
        {
            var recipe=entry.Value;
            byte[] source=File.ReadAllBytes(Path.Combine(nativeRoot,entry.Name));
            if(Hash(source)!=recipe.GetProperty("SourceHash").GetString())throw new InvalidDataException("Native source changed: "+entry.Name);
            using var patch=zip.GetEntry(recipe.GetProperty("Patch").GetString()!)!.Open();
            byte[] original=Apply(source,patch);
            if(Hash(original)!=recipe.GetProperty("ResultHash").GetString())throw new InvalidDataException("Recipe output changed: "+entry.Name);
            byte[] result=(byte[])original.Clone();
            var before=new MdlFile(source);var after=new MdlFile(original);
            int ear=Array.IndexOf(before.Attributes,"atr_top");
            var ranges=new List<int[]>();
            if(ear>=0)for(int lod=0;lod<before.LodCount;lod++)
            {
                var a=before.Lods[lod];var b=after.Lods[lod];
                for(int mi=0;mi<a.MeshCount;mi++)
                {
                    var x=before.Meshes[a.MeshIndex+mi];var y=after.Meshes[b.MeshIndex+mi];
                    if(before.Materials[x.MaterialIndex]!=after.Materials[y.MaterialIndex]||x.SubMeshCount!=y.SubMeshCount)
                        throw new InvalidDataException("Original mesh correspondence changed: "+entry.Name);
                    for(int si=0;si<x.SubMeshCount;si++)
                    {
                        var old=before.SubMeshes[x.SubMeshIndex+si];var now=after.SubMeshes[y.SubMeshIndex+si];
                        if((old.AttributeIndexMask&(1u<<ear))==0||old.IndexCount==0)continue;
                        if(now.IndexCount!=0)throw new InvalidDataException("Native ear section was not hidden: "+entry.Name);
                        int count=checked((int)old.IndexCount*2);
                        int from=checked((int)BitConverter.ToUInt32(source,28+4*lod)+(int)old.IndexOffset*2);
                        int to=checked((int)BitConverter.ToUInt32(original,28+4*lod)+(int)now.IndexOffset*2);
                        if(count%6!=0||!source.AsSpan(from,count).SequenceEqual(original.AsSpan(to,count)))
                            throw new InvalidDataException("Native ear indices were unexpectedly edited: "+entry.Name);
                        if(!ranges.Any(r=>r[0]==to&&r[1]==count))ranges.Add([to,count]);
                    }
                }
            }
            ranges=ranges.OrderBy(r=>r[0]).ToList();
            for(int i=0;i<ranges.Count;i++)
            {
                var r=ranges[i];
                if(i>0&&ranges[i-1][0]+ranges[i-1][1]>r[0])throw new InvalidDataException("Overlapping ear ranges");
                result.AsSpan(r[0],r[1]).Clear();
            }
            rows[entry.Name]=new {SourceHash=Hash(source),ResultHash=Hash(original),EarlessHash=Hash(result),HiddenEarRanges=ranges,RemovedTriangles=ranges.Sum(r=>r[1]/6)};
        }
        File.WriteAllText(report,JsonSerializer.Serialize(rows,new JsonSerializerOptions{WriteIndented=true}));
        Console.WriteLine($"Verified hidden native ear index ranges across all {rows.Count} source-verified hair/face recipes.");
    }
    private static string Hash(byte[] bytes)=>Convert.ToHexStringLower(SHA256.HashData(bytes));
    internal static byte[] Apply(byte[] source,Stream stream)
    {
        using var input=new BinaryReader(stream);
        if(input.ReadUInt32()!=0x31504641)throw new InvalidDataException("Invalid recipe");
        int size=input.ReadInt32();using var output=new MemoryStream(size);
        while(output.Length<size)
        {
            byte kind=input.ReadByte();int count=input.ReadInt32();
            if(count<=0||count>size-output.Length)throw new InvalidDataException("Invalid recipe bounds");
            if(kind==0){int offset=input.ReadInt32();output.Write(source,offset,count);}
            else if(kind==1){var bytes=input.ReadBytes(count);if(bytes.Length!=count)throw new InvalidDataException("Truncated recipe");output.Write(bytes);}
            else throw new InvalidDataException("Invalid recipe operation");
        }
        if(input.BaseStream.ReadByte()!=-1)throw new InvalidDataException("Trailing recipe data");
        return output.ToArray();
    }
}
