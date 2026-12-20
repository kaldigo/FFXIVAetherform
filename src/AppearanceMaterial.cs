using System.Numerics;
using System.Text;

namespace Aetherform;

// MTRL changes are structural: preserve native constants, samplers and shading keys.
internal static class AppearanceMaterial
{
    private static ushort U(byte[] b, int p) => BitConverter.ToUInt16(b, p);
    private static void W(byte[] b, int p, int value) => BitConverter.GetBytes(checked((ushort)value)).CopyTo(b, p);

    // The supplied Matte and Pores materials differ only in this scalar.
    // Leave custom shaders and authored non-default values alone.
    internal static byte[]? Pores(byte[] b)
    {
        if(b.Length<16||ShaderName(b) is not ("skin.shpk" or PrivateShader))return null;
        int header=16+4*(b[12]+b[13]+b[14])+U(b,8)+b[15]+U(b,6);
        if(header+12>b.Length)return null;
        int keys=header+12+8*U(b,header+2),count=U(b,header+4);
        int data=keys+8*count+12*U(b,header+6);
        if(data+U(b,header)>b.Length)return null;
        for(int i=keys;i<keys+8*count;i+=8)
        {
            if(BitConverter.ToUInt32(b,i)!=0x4255f2f4 || U(b,i+6)!=4)continue;
            int offset=data+U(b,i+4);
            if(offset+4>data+U(b,header)||BitConverter.ToSingle(b,offset)!=63f)return null;
            var result=(byte[])b.Clone();
            BitConverter.GetBytes(60f).CopyTo(result,offset);
            return result;
        }
        return null;
    }

    internal const string PrivateShader="aetherform_skin.shpk";
    internal const string ShaderPath="shader/sm5/shpk/"+PrivateShader;
    internal const string LegacyTexture="chara/common/texture/decal_equip/_stigma.tex";
    internal const string LegacyShader="aetherform_legacy.shpk";
    internal const string LegacyPath="shader/sm5/shpk/"+LegacyShader;
    internal const uint DecalSampler=0x84a8d989; // g_AFLegacyMark
    internal static bool IsSkin(byte[] b)=>ShaderName(b)=="skin.shpk";
    internal static string ShaderName(byte[] b)
    {
        if(b.Length<16)throw new InvalidDataException("Truncated overlay material.");
        int start=16+4*(b[12]+b[13]+b[14]),offset=start+U(b,10),end=start+U(b,8);
        if(offset<start||offset>=end||end>b.Length)throw new InvalidDataException("Invalid material shader name.");
        int nul=Array.IndexOf(b,(byte)0,offset,end-offset);
        if(nul<0)throw new InvalidDataException("Invalid material shader name.");
        return Encoding.UTF8.GetString(b,offset,nul-offset);
    }

    internal static byte[] Shader(byte[] original,string name)
    {
        int start=16+4*(original[12]+original[13]+original[14]),length=U(original,8),offset=U(original,10);
        string current=Encoding.UTF8.GetString(original,start+offset,Array.IndexOf(original,(byte)0,start+offset)-(start+offset));
        if(current!="skin.shpk"&&!(current==PrivateShader&&name==LegacyShader))throw new InvalidDataException("This overlay supports native skin materials only.");
        byte[] text=Encoding.UTF8.GetBytes(name+'\0');using var output=new MemoryStream();
        output.Write(original.AsSpan(0,start+length));output.Write(text);output.Write(original.AsSpan(start+length));
        byte[] b=output.ToArray();W(b,10,length);W(b,8,length+text.Length);W(b,4,b.Length);return b;
    }

    internal static string DiffusePath(byte[] b)=>TexturePath(b,0x115306be);
    internal static string NormalPath(byte[] b)=>TexturePath(b,0x0c5ec1f1);
    private static string TexturePath(byte[] b,uint sampler)
    {
        int start=16+4*(b[12]+b[13]+b[14]),h=start+U(b,8)+b[15]+U(b,6),sb=h+12+U(b,h+2)*8+U(b,h+4)*8;
        for(int i=0;i<U(b,h+6);i++)if(BitConverter.ToUInt32(b,sb+i*12)==sampler)
        {
            int index=b[sb+i*12+8];if(index>=b[12])throw new InvalidDataException("Invalid diffuse sampler.");
            int offset=start+U(b,16+index*4);return Encoding.UTF8.GetString(b,offset,Array.IndexOf(b,(byte)0,offset)-offset);
        }
        throw new InvalidDataException("Overlay material has no diffuse sampler.");
    }

    internal static byte[] Diffuse(byte[] original,string path)=>ReplaceTexture(original,path,0x115306be);
    internal static byte[] Normal(byte[] original,string path)=>ReplaceTexture(original,path,0x0c5ec1f1);
    private static byte[] ReplaceTexture(byte[] original, string path,uint sampler)
    {
        byte[] b = (byte[])original.Clone(); int count = b[12] + b[13] + b[14], start = 16 + count * 4, length = U(b, 8);
        int h = start + length + b[15] + U(b, 6), sb = h + 12 + U(b, h + 2) * 8 + U(b, h + 4) * 8;
        int texture = -1;
        for (int i = 0; i < U(b, h + 6); i++) if (BitConverter.ToUInt32(b, sb + i * 12) == sampler) texture = b[sb + i * 12 + 8];
        if (texture < 0 || texture >= b[12]) throw new InvalidDataException("Overlay material has no diffuse sampler.");
        byte[] text = Encoding.UTF8.GetBytes(path + '\0');
        using var output = new MemoryStream(); output.Write(b.AsSpan(0, start + length)); output.Write(text); output.Write(b.AsSpan(start + length));
        b = output.ToArray(); W(b, 16 + texture * 4, length); W(b, 8, length + text.Length); W(b, 4, b.Length); return b;
    }

    internal static byte[] Overlay(byte[] original, string mask, uint sampler, uint[] parameters, Vector4[] colors)
    {
        if (parameters.Length != 4 || colors.Length != 4 || original.Length < 28) throw new InvalidDataException("Invalid overlay material.");
        byte[] b = (byte[])original.Clone();
        int textures = b[12], count = textures + b[13] + b[14], start = 16 + 4 * count;
        int strings = U(b, 8), additional = b[15], dataset = U(b, 6);
        int h = start + strings + additional + dataset;
        if (textures >= 255 || h + 12 > b.Length) throw new InvalidDataException("Invalid material header.");
        int values = U(b, h), keys = U(b, h + 2), constants = U(b, h + 4), samplers = U(b, h + 6);
        int cb = h + 12 + keys * 8, sb = cb + constants * 8, vb = sb + samplers * 12;
        if (vb + values != b.Length) throw new InvalidDataException("Unsupported material layout.");
        for (int i = 0; i < constants; i++)
            if (parameters.Contains(BitConverter.ToUInt32(b, cb + i * 8))) throw new InvalidDataException("Material already contains Aetherform overlays.");
        byte[] path = Encoding.UTF8.GetBytes(mask + '\0');
        using var output = new MemoryStream();
        output.Write(b.AsSpan(0, 16));
        // Texture descriptors precede UV and colour-set descriptors.
        output.Write(b.AsSpan(16, textures * 4));
        output.Write(BitConverter.GetBytes(checked((ushort)strings))); output.Write(new byte[2]);
        output.Write(b.AsSpan(16 + textures * 4, (count - textures) * 4));
        output.Write(b.AsSpan(start, strings)); output.Write(path);
        output.Write(b.AsSpan(start + strings, additional + dataset));
        output.Write(b.AsSpan(h, 12 + keys * 8));
        output.Write(b.AsSpan(cb, constants * 8));
        for (int i = 0; i < 4; i++)
        {
            output.Write(BitConverter.GetBytes(parameters[i])); output.Write(BitConverter.GetBytes(checked((ushort)(values + i * 16)))); output.Write(BitConverter.GetBytes((ushort)16));
        }
        output.Write(b.AsSpan(sb, samplers * 12));
        output.Write(BitConverter.GetBytes(sampler)); output.Write(BitConverter.GetBytes(0u)); output.WriteByte((byte)textures); output.Write(new byte[3]);
        output.Write(b.AsSpan(vb, values));
        foreach (var c in colors) foreach (float v in new[] { c.X, c.Y, c.Z, c.W }) output.Write(BitConverter.GetBytes(v));
        b = output.ToArray(); b[12]++;
        W(b, 4, b.Length); W(b, 8, strings + path.Length);
        h += 4 + path.Length;
        W(b, h, values + 64); W(b, h + 4, constants + 4); W(b, h + 6, samplers + 1);
        return b;
    }

    // UV2 and decal composition are already present in the skin shader. Bind
    // the game texture directly only on opted-in, generated body materials.
    internal static byte[]? WithLegacyDecal(byte[] b)
    {
        if(ShaderName(b)!=PrivateShader)return null;
        int h=16+4*(b[12]+b[13]+b[14])+U(b,8)+b[15]+U(b,6);
        int ns=U(b,h+6),sb=h+12+U(b,h+2)*8+U(b,h+4)*8;
        for(int i=0;i<ns;i++)if(BitConverter.ToUInt32(b,sb+12*i)==DecalSampler)return null;
        return AddTexture(Shader(b,LegacyShader),LegacyTexture,DecalSampler);
    }

    internal static byte[] AddTexture(byte[] original,string path,uint sampler)
    {
        byte[] b=original;int nt=b[12],count=nt+b[13]+b[14],start=16+count*4,strings=U(b,8);
        int h=start+strings+b[15]+U(b,6),ns=U(b,h+6),sb=h+12+U(b,h+2)*8+U(b,h+4)*8;
        if(nt==255||sb+ns*12>b.Length)throw new InvalidDataException("Invalid overlay texture table.");
        byte[] text=Encoding.UTF8.GetBytes(path+'\0');using var output=new MemoryStream();
        output.Write(b.AsSpan(0,16+nt*4));output.Write(BitConverter.GetBytes(checked((ushort)strings)));output.Write(new byte[2]);
        output.Write(b.AsSpan(16+nt*4,(count-nt)*4));output.Write(b.AsSpan(start,strings));output.Write(text);
        output.Write(b.AsSpan(start+strings,sb+ns*12-start-strings));output.Write(BitConverter.GetBytes(sampler));output.Write(BitConverter.GetBytes(0u));output.WriteByte((byte)nt);output.Write(new byte[3]);
        output.Write(b.AsSpan(sb+ns*12));b=output.ToArray();b[12]++;W(b,8,strings+text.Length);W(b,4,b.Length);W(b,h+4+text.Length+6,ns+1);return b;
    }
}
