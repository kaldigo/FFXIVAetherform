using System.Numerics;
using System.Text.Json;
using Proteus.Services;
using XivLiveMesh;

namespace Aetherform.Geometry;

// Body points at the immutable neutral selection, targets at the visible, morphed MDLs.
public sealed record ShapeRefit(string Layout,string Body,BodyGeometryMorph? Morph)
{
    public string? HandSource {get;init;}
    public string? FootSource {get;init;}
    public ushort BindingRace {get;init;}=201;
    public string? BindingSource {get;init;}
    public byte[]? BindingDeformer {get;init;}
    public CustomFitBundle? AnchorBundle {get;init;}
    public byte[]? RegistrationBody {get;init;}
    public ushort Race=>Layout switch{"female"=>201,"standard"=>101,"highlander"=>301,_=>throw new InvalidDataException("Unsupported shape layout")};
    public static IEnumerable<object> BodyAvailability()
    {
        // Highlander lower meshes normally inherit Midlander. Select the
        // generated Highlander draw directly so the game cannot scale it twice.
        foreach(var set in new[]{"0000","0279"})
        foreach(var slot in new[]{"_top","_dwn"})
            if(RacialModelBake.Switch($"chara/equipment/e{set}/model/c0301e{set}{slot}.mdl",301) is {} mod)yield return mod;
    }
    public string Bare(string slot)=>$"chara/equipment/e0000/model/c{Race:D4}e0000{slot}.mdl";
    private sealed record Rig(string[] Names,int[] Parents,float[] Pose);
    public static Dictionary<string,Matrix4x4> Matrices(string layout,BodyGeometryMorph morph)
    {
        if(layout=="female")return morph.Matrices();
        string code=layout switch{"standard"=>"0101","highlander"=>"0301",_=>throw new InvalidDataException("Unsupported morph rig")};
        using var input=typeof(ShapeRefit).Assembly.GetManifestResourceStream("Aetherform.shape.c"+code+".json")!;
        var rig=JsonSerializer.Deserialize<Rig>(input)!;
        return morph.Matrices(rig.Names,rig.Parents,rig.Pose);
    }
    public byte[] ConvertRace(byte[] model,ushort from,byte[]? pbd,byte[]? skeleton,bool back=false)
    {
        if(from==Race)return model;
        if(Race==201)return RuntimeSource.RaceSpace(model,from,pbd,skeleton,back);
        if(from==101&&back)return model;
        var rig=skeleton==null?null:HavokSkeleton.Read(skeleton);
        if(rig==null||pbd==null)throw new InvalidDataException("Missing male race rig.");
        var who=new RacialModelBake.Wearer(from,rig.ParentMap(),new PbdFile(pbd));
        var route=new RacialModelBake.Route(from,Race,from!=101);
        string reason;
        return (back?route.Back(model,who,out reason):route.Into(model,who,out reason))??throw new InvalidDataException(reason);
    }

    public string Prepare(string job,string engine,string snapshot,string input,string nativeBodies,byte[] original,
        Dictionary<string,string> originals,Dictionary<string,string> targets,object? indexMaps)
    {
        var assembly=typeof(ShapeRefit).Assembly;
        const string prefix="Aetherform.shape.";
        foreach(string resource in assembly.GetManifestResourceNames().Where(k=>k.StartsWith(prefix)&&k.EndsWith(".py")))
        {
            using var stream=assembly.GetManifestResourceStream(resource)!;
            Aether.IO.AtomicFile.Write(Path.Combine(job,resource[prefix.Length..]),outFile=>stream.CopyTo(outFile));
        }
        var matrices=Morph==null?null:Matrices(Layout,Morph).ToDictionary(k=>k.Key,k=>{
            var m=k.Value;
            return new[]{m.M11,m.M12,m.M13,m.M21,m.M22,m.M23,m.M31,m.M32,m.M33,m.M41,m.M42,m.M43};
        });
        var stock=originals.ToDictionary(k=>k.Key,k=>RuntimeSource.Inspect(k.Value,Path.Combine(job,"stock"+k.Key)));
        string cache=Path.Combine(Path.GetDirectoryName(Body)!,"fitting",ResolverRevision.Value);
        string[]? registration=null;
        if(RegistrationBody!=null)
        {
            // A racial bake can move matching skin corners by different amounts
            // depending on each model's blend weights. Verify before conversion.
            string Inspect(string name,byte[] bytes)
            {
                string file=Path.Combine(job,name+".mdl");
                Aether.IO.AtomicFile.WriteAllBytes(file,bytes);
                return RuntimeSource.Inspect(file,Path.Combine(job,name));
            }
            registration=[Inspect("unscaled",original),Inspect("stock",RegistrationBody)];
        }
        var anchors=Layout=="female"?CustomLower.Prepare(job,AnchorBundle,original):[];
        var request=new{layout=Layout,anchors,registration,body=Body,engine,cache,matrices,stock,snapshot,source=input,indexMaps,originals,targets,nativeBodies,output=Path.Combine(job,"output")};
        Aether.IO.AtomicFile.WriteAllText(Path.Combine(job,"request.json"),JsonSerializer.Serialize(request));
        return Path.Combine(job,"shape_worker.py");
    }
}
