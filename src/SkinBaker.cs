using System.Numerics;
using BCnEncoder.Decoder;
using BCnEncoder.Shared;

namespace Aetherform;

// Linear customization values, captured once per job. No game objects on the worker.
internal sealed record SkinLook(Vector3 Skin,Vector3 Hair,Vector3 Highlights)
{
    internal static SkinLook FromTable(byte[] table,int tribe,int sex,int skin,int hair,int highlights,bool enabled)
    {
        if(tribe is <1 or >16||sex is <0 or >1||new[]{skin,hair,highlights}.Any(x=>x is <0 or >255))
            throw new InvalidDataException("Invalid skin customization.");
        Vector3 Read(int index)
        {
            int i=index*4;
            if(i+4>table.Length)throw new InvalidDataException("Missing game customization colours.");
            Vector3 c=new Vector3(table[i],table[i+1],table[i+2])/255f;
            return c*c;
        }
        // human.cmp has separate render and interface palettes. Hair has a
        // second, unused sheen entry for every main colour in the render table.
        int row=4608+((tribe-1)*2+sex)*1280;
        var main=Read(row+256+hair*2);
        return new(Read(row+skin),main,enabled?Read(256+highlights):main);
    }
}

internal static class SkinBaker
{
    internal readonly record struct Level(int Width,int Height,byte[] Bgra)
    {
        internal Vector4 Pixel(int i)=>new Vector4(Bgra[i+2],Bgra[i+1],Bgra[i],Bgra[i+3])/255f;
        internal Vector4 Sample(int x,int y,int w,int h)
        {
            if(w==Width&&h==Height)return Pixel((y*w+x)*4);
            float u=Math.Clamp((x+.5f)*Width/w-.5f,0,Width-1),v=Math.Clamp((y+.5f)*Height/h-.5f,0,Height-1);
            int left=(int)u,right=Math.Min(Width-1,left+1),top=(int)v*Width,bottom=Math.Min(Height-1,(int)v+1)*Width;
            return Vector4.Lerp(Vector4.Lerp(Pixel((top+left)*4),Pixel((top+right)*4),u-left),
                Vector4.Lerp(Pixel((bottom+left)*4),Pixel((bottom+right)*4),u-left),v-(int)v);
        }
        internal Level Half()
        {
            int w=Math.Max(1,Width/2),h=Math.Max(1,Height/2);
            var data=new byte[w*h*4];
            for(int y=0;y<h;y++)for(int x=0;x<w;x++)
            {
                int a=(2*y*Width+2*x)*4,b=a+(Width>1?4:0),dy=Height>1?4*Width:0;
                for(int c=0;c<4;c++)data[4*(y*w+x)+c]=(byte)((Bgra[a+c]+Bgra[b+c]+Bgra[a+dy+c]+Bgra[b+dy+c]+2)/4);
            }
            return new(w,h,data);
        }
    }
    private sealed class Image
    {
        readonly byte[] data;
        readonly int format,count;
        public readonly int Width,Height;
        int current=-1;
        Level level;
        public Image(byte[] bytes)
        {
            data=bytes;
            if(bytes.Length<80)throw new InvalidDataException("Truncated skin texture.");
            Width=BitConverter.ToUInt16(bytes,8);Height=BitConverter.ToUInt16(bytes,10);
            format=BitConverter.ToInt32(bytes,4);count=bytes[14]&127;
            if(Width is <1 or >4096||Height is <1 or >4096||!BitOperations.IsPow2(Width)||!BitOperations.IsPow2(Height)
                ||count is <1 or >13||BitConverter.ToUInt16(bytes,12)>1||bytes[15]>1)
                throw new InvalidDataException("Unsupported skin texture dimensions. Use shader mode.");
        }
        public Level At(int w,int h)
        {
            int n=0;
            while(n<12&&Math.Max(1,Width>>(n+1))>=w&&Math.Max(1,Height>>(n+1))>=h)n++;
            if(n==current)return level;
            int i=Math.Min(n,count-1),offset=BitConverter.ToInt32(data,28+4*i);
            int x=Math.Max(1,Width>>i),y=Math.Max(1,Height>>i);
            bool raw=format is 0x1450 or 0x1451;
            int size=raw?4*x*y:((x+3)/4)*((y+3)/4)*(format==0x3420?8:16);
            if(offset<80||offset>data.Length-size)throw new InvalidDataException("Invalid skin mip offset.");
            byte[] bytes=data.AsSpan(offset,size).ToArray();
            if(!raw)
            {
                var codec=format switch
                {
                    0x3420=>CompressionFormat.Bc1WithAlpha,0x3430=>CompressionFormat.Bc2,
                    0x3431=>CompressionFormat.Bc3,0x6432=>CompressionFormat.Bc7,
                    _=>throw new InvalidDataException($"Unsupported skin texture format {format:X}. Use shader mode.")
                };
                var pixels=new BcDecoder().DecodeRaw(bytes,x,y,codec);
                bytes=new byte[4*x*y];
                for(int p=0;p<x*y;p++)
                {
                    var c=pixels[p];bytes[p*4]=c.b;bytes[p*4+1]=c.g;bytes[p*4+2]=c.r;bytes[p*4+3]=c.a;
                }
            }
            else if(format==0x1451)for(int p=3;p<bytes.Length;p+=4)bytes[p]=255;
            level=new(x,y,bytes);
            for(;i<n;i++)level=level.Half();
            current=n;return level;
        }
    }

    private static byte Byte(float x)=>(byte)Math.Clamp((int)MathF.Round(x*255),0,255);
    private static void Store(byte[] data,int p,Vector4 value)
    {
        data[p]=Byte(value.Z);data[p+1]=Byte(value.Y);data[p+2]=Byte(value.X);data[p+3]=Byte(value.W);
    }
    private static float Srgb(float x)=>x<.0031308f?x*12.92f:1.055f*MathF.Pow(x,1/2.4f)-.055f;
    private static Vector3 Rgb(Vector4 v)=>new(v.X,v.Y,v.Z);
    private static void Header(MemoryStream stream,int w,int h)
    {
        stream.Write(new byte[80]);var b=stream.GetBuffer();
        BitConverter.GetBytes(0x800000).CopyTo(b,0);BitConverter.GetBytes(0x1450).CopyTo(b,4);
        BitConverter.GetBytes((ushort)w).CopyTo(b,8);BitConverter.GetBytes((ushort)h).CopyTo(b,10);b[12]=1;
        int count=BitOperations.Log2((uint)Math.Max(w,h))+1;b[14]=(byte)count;
        b[20]=(byte)Math.Min(1,count-1);b[24]=(byte)Math.Min(2,count-1);
    }
    private static void Write(MemoryStream stream,int mip,byte[] bytes)
    {
        BitConverter.GetBytes((int)stream.Position).CopyTo(stream.GetBuffer(),28+4*mip);stream.Write(bytes);
    }

    internal static (byte[] Diffuse,byte[]? Normal) Bake(byte[] diffuse,byte[]? normal,byte[] mask,
        Vector4[] colors,byte[]?[] palettes,SkinLook look,CancellationToken token)
    {
        var source=new Image(diffuse);var tint=normal==null?null:new Image(normal);
        var coverage=new Image(mask);
        var art=palettes.Select(b=>b==null?null:new Image(b)).ToArray();
        var inks=colors.Select(c=>c.W==0?new Vector3(Srgb(c.X),Srgb(c.Y),Srgb(c.Z)):c.W==1?look.Hair:look.Highlights).ToArray();
        int width=Math.Max(source.Width,Math.Max(coverage.Width,tint?.Width??0));
        int height=Math.Max(source.Height,Math.Max(coverage.Height,tint?.Height??0));
        foreach(var a in art)if(a!=null){width=Math.Max(width,a.Width);height=Math.Max(height,a.Height);}
        using var rgb=new MemoryStream();using var normals=new MemoryStream();
        Header(rgb,width,height);if(tint!=null)Header(normals,width,height);
        for(int mip=0;;mip++)
        {
            token.ThrowIfCancellationRequested();
            int w=Math.Max(1,width>>mip),h=Math.Max(1,height>>mip);
            var d=source.At(w,h);var n=tint?.At(w,h);var m=coverage.At(w,h);
            var images=art.Select(i=>i?.At(w,h)).ToArray();
            var output=new byte[w*h*4];var detail=n==null?null:new byte[output.Length];
            Parallel.For(0,h,new ParallelOptions{CancellationToken=token,MaxDegreeOfParallelism=4},y=>
            {
                for(int x=0;x<w;x++)
                {
                    var pixel=d.Sample(x,y,w,h);var masks=m.Sample(x,y,w,h);
                    var original=Rgb(pixel);var paint=original;
                    var linked=Vector3.Zero;float weight=0;
                    for(int i=0;i<4;i++)
                    {
                        float alpha=masks[i],mode=colors[i].W;
                        if(alpha<=0||mode<0)continue;
                        if(mode==0||mode==3)
                        {
                            var ink=inks[i];
                            if(mode==3)
                            {
                                var sample=images[i]!.Value.Sample(x,y,w,h);
                                if(sample.W<=0)continue;
                                ink=Vector3.Min(Vector3.One,Rgb(sample)/sample.W);
                            }
                            paint=Vector3.Lerp(paint,ink,alpha);
                            linked*=1-alpha;weight*=1-alpha;
                        }
                        else
                        {
                            linked=Vector3.Lerp(linked,inks[i],alpha);
                            weight+=(1-weight)*alpha;
                        }
                    }
                    int p=4*(y*w+x);
                    if(n is {} normalLevel)
                    {
                        var map=normalLevel.Sample(x,y,w,h);
                        if(weight>0)
                        {
                            // Native skin multiplies squared diffuse by lerp(1,skin,B).
                            // Relax only the tint mask to avoid clipping bright linked ink.
                            var native=Vector3.Lerp(Vector3.One,look.Skin,map.Z);
                            var target=paint*paint*native*(1-weight)+original*original*linked;
                            map.Z=Byte(map.Z*(1-weight))/255f;
                            var gain=Vector3.Lerp(Vector3.One,look.Skin,map.Z);
                            paint=Vector3.SquareRoot(target/Vector3.Max(gain,new Vector3(1e-8f)));
                        }
                        Store(detail!,p,map);
                    }
                    Store(output,p,new(paint,pixel.W));
                }
            });
            Write(rgb,mip,output);if(detail!=null)Write(normals,mip,detail);
            if(w==1&&h==1)break;
        }
        return (rgb.ToArray(),tint==null?null:normals.ToArray());
    }
}
