namespace Aetherform;

internal static class OverlayBinary
{
    internal static byte[] Decode(byte[] bytes)
    {
        if(bytes.Length<8)throw new InvalidDataException("Truncated overlay image.");
        if(bytes[3]!=(byte)'2')return bytes;
        string magic=System.Text.Encoding.ASCII.GetString(bytes,0,4);
        int channels=magic switch{"AFM2"=>1,"AFI2" or "AFR2"=>4,_=>throw new InvalidDataException("Unknown compressed overlay image.")};
        int width=BitConverter.ToUInt16(bytes,4),height=BitConverter.ToUInt16(bytes,6);
        if(width is <1 or >4096||height is <1 or >4096)throw new InvalidDataException("Invalid compressed overlay dimensions.");
        byte[] output=new byte[8+width*height*channels];bytes.AsSpan(0,8).CopyTo(output);output[3]=(byte)'1';
        using var stream=new System.IO.Compression.ZLibStream(new MemoryStream(bytes,8,bytes.Length-8),System.IO.Compression.CompressionMode.Decompress);
        try{stream.ReadExactly(output.AsSpan(8));}catch(EndOfStreamException ex){throw new InvalidDataException("Truncated compressed overlay image.",ex);}
        if(stream.ReadByte()!=-1)throw new InvalidDataException("Oversized compressed overlay image.");return output;
    }
}

internal static class OverlayPalette
{
    private static (int Width,int Height) Size(byte[] image,string magic)
    {
        if(image.Length<8||System.Text.Encoding.ASCII.GetString(image,0,4)!=magic)throw new InvalidDataException("Invalid overlay palette image.");
        int width=BitConverter.ToUInt16(image,4),height=BitConverter.ToUInt16(image,6);
        if(width is <1 or >4096||height is <1 or >4096||image.Length!=8+width*height*4)throw new InvalidDataException("Invalid overlay palette dimensions.");
        return(width,height);
    }
    internal static byte[] Preset(byte[] image)
    {
        image=OverlayBinary.Decode(image);
        var(width,height)=Size(image,"AFI1");return AppearanceAssets.Texture(image[8..],width,height,true);
    }
    internal static byte[] Custom(byte[] regions,OverlayDefinition definition,OverlayChoice choice)
    {
        regions=OverlayBinary.Decode(regions);
        var(width,height)=Size(regions,"AFR1");int channels=definition.ColorChannels.Length;
        if(channels is <1 or >4)throw new InvalidDataException("Overlays support one to four custom ink colours.");
        var inks=Enumerable.Range(0,channels).Select(i=>definition.ResolveColor(new(){Color="Custom",Custom=definition.CustomColor(choice,i)})).ToArray();
        var rgba=new byte[width*height*4];
        byte Encode(float v)=> (byte)MathF.Round(Math.Clamp(v<=.0031308f?v*12.92f:1.055f*MathF.Pow(v,1/2.4f)-.055f,0,1)*255);
        for(int p=0;p<width*height;p++)
        {
            float red=0,green=0,blue=0,total=0;
            for(int c=0;c<channels;c++){float weight=regions[8+p*4+c]/255f;total+=weight;red+=weight*inks[c].X;green+=weight*inks[c].Y;blue+=weight*inks[c].Z;}
            if(total>0){rgba[p*4]=Encode(red/total);rgba[p*4+1]=Encode(green/total);rgba[p*4+2]=Encode(blue/total);}
            rgba[p*4+3]=total>0?(byte)255:(byte)0;
        }
        return AppearanceAssets.Texture(rgba,width,height,true);
    }
}
