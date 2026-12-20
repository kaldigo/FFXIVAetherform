using System.Numerics;

namespace Aetherform;

internal static class BakeChecks
{
    private static void Require(bool ok,string error)
    {
        if(!ok)throw new InvalidDataException(error);
    }

    internal static void Samples()
    {
        const int count=256;
        var rng=new Random(101);
        byte[] Bytes()
        {
            var bytes=new byte[4*count];
            rng.NextBytes(bytes);
            return bytes;
        }
        var rgb=Bytes();var normal=Bytes();var masks=Bytes();var palette=Bytes();
        var look=new SkinLook(new(.05f,.2f,.8f),new(.01f,.3f,.68f),new(.92f,.8f,.3f));
        Vector4[] colors=[new(.34f,.54f,.1f,0),new(0,0,0,1),new(1,1,1,3),new(0,0,0,2)];
        byte[] Tex(byte[] data,bool paint=false)=>AppearanceAssets.Texture(data,count,1,paint);
        byte[] art=Tex(palette,true);
        var (d,n)=SkinBaker.Bake(Tex(rgb),Tex(normal),Tex(masks),colors,[null,null,art,null],look,default);
        int[] Sample(byte[] data,int i)=>[data[i+2],data[i+1],data[i],data[i+3]];
        var TexRgb=Tex(rgb);
        var rows=Enumerable.Range(0,count).Select(i=>new{
            rgb=Sample(TexRgb,i*4+80),normal=normal[i*4+2],mask=masks[(i*4)..(i*4+4)].Select(x=>(int)x),
            palette=Sample(art,i*4+80),baked=Sample(d,i*4+80),tint=n![i*4+80]});
        Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(rows));
    }

    internal static void Run()
    {
        byte[] Solid(byte r,byte g,byte b,byte a)=>AppearanceAssets.Texture([r,g,b,a],1,1);
        var look=new SkinLook(new(.2f),new(.5f),new(.9f));
        var diffuse=Solid(200,135,120,173);
        var normal=Solid(100,150,255,32);
        var mask=Solid(192,0,0,0);
        byte[]?[] palettes=new byte[4][];
        Vector4[] layers=[new(0,0,0,2),new(0,0,0,-1),new(0,0,0,-1),new(0,0,0,-1)];
        var result=SkinBaker.Bake(diffuse,normal,mask,layers,palettes,look,default);
        var n=result.Normal!;
        Require(n[82]==100&&n[81]==150&&n[83]==32&&n[80]==63&&result.Diffuse[83]==173,"Normal direction, tint or alpha was lost");
        var expected=200*Math.Sqrt(.2+(.9-.2)*192/255);
        var actual=result.Diffuse[82]*Math.Sqrt(1-.8*n[80]/255);
        Require(Math.Abs(expected-actual)<1,"Linked ink output differs");
        layers[1]=new(1,0,0,0);
        var covered=SkinBaker.Bake(diffuse,normal,Solid(255,255,0,0),layers,palettes,look,default);
        Require(covered.Diffuse[82]==255&&covered.Diffuse[81]==0&&covered.Normal![80]==255,"Late fixed layer failed");
        layers[3]=new(0,0,0,3);palettes[3]=Solid(50,100,0,128);
        var palette=SkinBaker.Bake(diffuse,null,Solid(0,0,0,255),layers,palettes,look,default);
        Require(palette.Diffuse[82]==100&&palette.Diffuse[81]==199&&palette.Normal==null,"Premultiplied ink recovery");
        byte[] table=new byte[40000*4];
        table[(4608+256+2)*4]=255;table[(256+2)*4+1]=255;
        Require(SkinLook.FromTable(table,1,0,0,1,2,true).Highlights==Vector3.UnitY&&
            SkinLook.FromTable(table,1,0,0,1,2,false).Highlights==Vector3.UnitX,"Highlight routing");
        var mipTest=AppearanceAssets.Texture([128,128,128,255,128,128,128,255,128,128,128,255,128,128,128,255],2,2);
        var mip=SkinBaker.Bake(mipTest,normal,mask,layers,palettes,look,default);
        Require(mip.Diffuse[14]==2&&BitConverter.ToInt32(mip.Diffuse,32)==96&&mip.Diffuse.Length==100,"Mip layout");
        Console.WriteLine("Baked linked highlights, four slots, native channels, palette, colour table and mips passed.");
    }

    internal static void Assets(AppearanceAssets assets,string game,string bibo,string textures)
    {
        const string body="chara/human/c0201/obj/body/b0001/material/v0001/mt_c0201b0001_bibo.mtrl";
        const string face="chara/human/c0801/obj/face/f0002/material/mt_c0801f0002_fac_a.mtrl";
        var originals=new Dictionary<string,byte[]>{
            [body]=File.ReadAllBytes(bibo),[face]=File.ReadAllBytes(Path.Combine(game,face)),
            ["shader/sm5/shpk/skin.shpk"]=File.ReadAllBytes(Path.Combine(game,"shader/sm5/shpk/skin.shpk"))};
        var source=originals[body];
        foreach(string path in new[]{AppearanceMaterial.DiffusePath(source),AppearanceMaterial.NormalPath(source)})
            originals[path]=File.ReadAllBytes(Directory.EnumerateFiles(textures,Path.GetFileName(path),SearchOption.AllDirectories).First());
        byte[]? Read(string path)=>originals.TryGetValue(path,out var bytes)?bytes:
            path.EndsWith(".tex")&&File.Exists(Path.Combine(game,path))?File.ReadAllBytes(Path.Combine(game,path)):null;
        var look=new SkinLook(new(.2f,.45f,.8f),new(.4f),new(.9f,.5f,.2f));
        foreach(var color in new[]{"Highlights","Custom"})
        {
            var choices=new Dictionary<string,OverlayChoice>{{"clan-marks",new(){Enabled=true,Color=color,Custom="#71A532"}}};
            var result=assets.Overlays(choices,Read,bake:look);
            Require(!result.Keys.Any(p=>p.EndsWith(".shpk")||p.StartsWith("chara/aetherform/overlays/")),"Shader resources leaked");
            foreach(var path in new[]{body,face})
            {
                var m=File.ReadAllBytes(result[path]);
                var d=AppearanceMaterial.DiffusePath(m);
                var n=AppearanceMaterial.NormalPath(m);
                Require(AppearanceMaterial.IsSkin(m)&&m[12]==originals[path][12]&&result.ContainsKey(d)&&
                    (color=="Highlights"?result.ContainsKey(n):n==AppearanceMaterial.NormalPath(originals[path])),"Native material graph: "+path);
                Require(File.Exists(result[d])&&File.ReadAllBytes(result[d])[14]>1,"Missing mips");
                Console.WriteLine($"{color}: {Path.GetFileName(path)} native shader, {new FileInfo(result[d]).Length} diffuse bytes");
            }
            var repeated=assets.Overlays(choices,Read,bake:look);
            Require(result.All(p=>repeated[p.Key]==p.Value),"Different cached bake");
            var preview=assets.Overlays(choices,Read);
            Require(preview.ContainsKey(AppearanceMaterial.ShaderPath)&&!preview.Keys.Any(p=>p.Contains("/baked/")),"Shader preview fallback");
        }
    }
}
