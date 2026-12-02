using System.Globalization;
using System.Text.Json.Nodes;
using System.Security.Cryptography;
namespace Aetherform;

internal static class NailMaterials
{
    internal const string GroupName="Aetherform managed: Nail colors";
    private static ushort U(byte[] b,int at)=>BitConverter.ToUInt16(b,at);
    internal static byte[] Recolor(byte[] source,string first,string second)
    {
        var colors=new[]{Parse(first),Parse(second)};var output=(byte[])source.Clone();
        if(source.Length<16)throw new InvalidDataException("Unreadable nail material.");
        int additional=16+4*(source[12]+source[13]+source[14])+U(source,8),table=additional+source[15];
        if(source[15]<4||table+2176>source.Length||U(source,6)<2176||(BitConverter.ToUInt32(source,additional)&0xC)!=0xC)throw new InvalidDataException("Nail material is missing its verified color/dye tables.");
        for(int i=0;i<32;i++)
        {
            int dye=table+2048+4*i;uint flags=BitConverter.ToUInt32(source,dye);int channel=(int)((flags>>27)&3);
            if((flags&1)==0||channel>1)continue;
            for(int c=0;c<3;c++)BitConverter.GetBytes((Half)colors[channel][c]).CopyTo(output,table+64*i+2*c);
            BitConverter.GetBytes(flags&~1u).CopyTo(output,dye); // Custom colors must not be replaced by equipment dye.
        }
        return output;
    }
    private static float[] Parse(string value)
    {
        if(value.Length!=7||value[0]!='#')throw new InvalidDataException("Invalid nail color.");
        return Enumerable.Range(0,3).Select(i=>{
            float srgb=byte.Parse(value.AsSpan(1+2*i,2),NumberStyles.HexNumber,CultureInfo.InvariantCulture)/255f;
            return srgb<=.04045f?srgb/12.92f:MathF.Pow((srgb+.055f)/1.055f,2.4f);
        }).ToArray();
    }
    internal static void AddOptions(string directory,JsonObject metadata,IEnumerable<AetherPreset> presets)
    {
        var groups=metadata["Groups"]!.AsArray();
        var original=groups.OfType<JsonObject>().FirstOrDefault(g=>g["Name"]?.GetValue<string>()==GroupName);
        var group=original??new JsonObject{["Name"]=GroupName,["Id"]="9f5af4d2-e152-4ddf-ab77-036617f11b07",["Type"]="Single",["Priority"]=100,["Page"]=3,["DefaultSettings"]=0,["Options"]=new JsonArray(new JsonObject{["Name"]="Original"})};
        if(original==null)groups.Add(group);
        var options=group["Options"]!.AsArray();
        var required=groups.OfType<JsonObject>().First(g=>g["Name"]?.GetValue<string>()=="Required Files")["Options"]![0]!["Files"]!.AsObject();
        foreach(var preset in presets)
        {
            string name=preset.Id.ToString("N");var option=options.OfType<JsonObject>().FirstOrDefault(o=>o["Name"]?.GetValue<string>()==name);
            if(option==null){option=new JsonObject{["Name"]=name};options.Add(option);}
            var files=new JsonObject();
            foreach(var pair in required.Where(p=>p.Key.Contains("_yafinger.mtrl",StringComparison.Ordinal)||p.Key.Contains("_yatoe.mtrl",StringComparison.Ordinal)))
            {
                bool finger=pair.Key.Contains("_yafinger",StringComparison.Ordinal);
                string file=Path.GetFullPath(Path.Combine(directory,pair.Value!.GetValue<string>()));
                if(!file.StartsWith(Path.GetFullPath(directory)+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))throw new InvalidDataException("Invalid nail source path.");
                byte[] bytes=Recolor(File.ReadAllBytes(file),finger?preset.Nails.Finger1:preset.Nails.Toe1,finger?preset.Nails.Finger2:preset.Nails.Toe2);
                string relative="aetherform/nails/"+Convert.ToHexStringLower(SHA256.HashData(bytes))+".mtrl",target=Path.Combine(directory,relative);
                Directory.CreateDirectory(Path.GetDirectoryName(target)!);if(!File.Exists(target))File.WriteAllBytes(target,bytes);files[pair.Key]=relative;
            }
            option["Files"]=files;
        }
    }
}
