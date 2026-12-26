using System.Text.Json;
using System.Security.Cryptography;
using Aetherform.Geometry;

namespace Aetherform;

internal static class CustomiseMorphStore
{
    internal sealed record Choice(string Id,string Name,BodyGeometryMorph Morph);
    internal static string DirectoryPath=>Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),"XIVLauncher","pluginConfigs","CustomizePlus");
    internal static Choice[] Read(string root)
    {
        var templates=new Dictionary<Guid,(string Name,Dictionary<string,BodyGeometryMorph.BoneEdit> Bones)>();
        foreach(string file in Files("templates"))
        {
            using var doc=JsonDocument.Parse(File.ReadAllBytes(file));var value=doc.RootElement;
            if(value.GetProperty("Version").GetInt32()!=7)throw new InvalidDataException("Unsupported Customise+ template version: "+Path.GetFileName(file));
            var id=value.GetProperty("UniqueId").GetGuid();
            var bones=value.GetProperty("Bones").Deserialize<Dictionary<string,BodyGeometryMorph.BoneEdit>>()??throw new InvalidDataException("Missing Customise+ bone instructions.");
            templates.Add(id,(value.GetProperty("Name").GetString()??id.ToString(),bones));
        }
        var choices=new List<Choice>();
        foreach(string file in Files("profiles"))
        {
            using var doc=JsonDocument.Parse(File.ReadAllBytes(file));var value=doc.RootElement;
            if(value.GetProperty("Version").GetInt32()!=6)throw new InvalidDataException("Unsupported Customise+ profile version: "+Path.GetFileName(file));
            string id="profile:"+value.GetProperty("UniqueId").GetGuid();string name=value.GetProperty("Name").GetString()??id;
            var bones=new Dictionary<string,BodyGeometryMorph.BoneEdit>();
            foreach(var entry in value.GetProperty("Templates").EnumerateArray().Where(e=>e.GetProperty("Enabled").GetBoolean()))
            {
                if(!templates.TryGetValue(entry.GetProperty("TemplateId").GetGuid(),out var t))throw new InvalidDataException("Customise+ profile references a missing template: "+name);
                foreach(var pair in t.Bones)bones.TryAdd(pair.Key,pair.Value); // First/highest template owns each bone.
            }
            Add(id,name,bones);
        }
        foreach(var (id,t) in templates)Add("template:"+id,t.Name+" (template)",t.Bones);
        return choices.OrderBy(c=>c.Name,StringComparer.OrdinalIgnoreCase).ThenBy(c=>c.Id,StringComparer.Ordinal).ToArray();
        IEnumerable<string> Files(string kind)=>Directory.Exists(Path.Combine(root,kind))?System.IO.Directory.EnumerateFiles(Path.Combine(root,kind),"*.json").Order(StringComparer.Ordinal):[];
        void Add(string id,string name,Dictionary<string,BodyGeometryMorph.BoneEdit> bones)
        {var morph=new BodyGeometryMorph{SourceId=id,Name=name,Bones=bones};morph.Validate();choices.Add(new(id,name,morph));}
    }
    internal static Dictionary<string,string> Apply(string cache,IReadOnlyDictionary<string,string> files,BodyGeometryMorph? morph,Func<string,byte[]>? readGame=null)=>
        ApplyForLayout(cache,files,morph,readGame,"");
    internal static Dictionary<string,string> ApplyForLayout(string cache,IReadOnlyDictionary<string,string> files,BodyGeometryMorph? morph,Func<string,byte[]>? readGame=null,string layout="")
    {
        var result=new Dictionary<string,string>(files);if(morph==null)return result;
        morph.Validate();var matrices=layout==""?morph.Matrices():ShapeRefit.Matrices(layout,morph);Directory.CreateDirectory(cache);
        foreach(var (game,path) in files.Where(p=>p.Value.EndsWith(".mdl",StringComparison.OrdinalIgnoreCase)))
        {
            if(layout is "standard" or "highlander" && !game.Contains(layout=="standard"?"/model/c0101":"/model/c0301"))continue;
            var source=Path.IsPathFullyQualified(path)?File.ReadAllBytes(path):readGame?.Invoke(path)??throw new InvalidDataException("Cannot morph unresolved AF model: "+game);
            string hash=Convert.ToHexStringLower(SHA256.HashData(source));
            string output=Path.Combine(cache,hash+"-"+(layout==""?"":layout+"-")+morph.Revision+".mdl");
            if(!File.Exists(output))
            {
                Aether.IO.AtomicFile.WriteAllBytes(output,BodyGeometryMorph.Apply(source,matrices));
            }
            result[game]=output;
        }
        if(layout=="female")
            foreach(var (game,path) in files)
                if(game.EndsWith("b0001.sklb",StringComparison.OrdinalIgnoreCase)&&
                   game.Contains("/skeleton/base/",StringComparison.OrdinalIgnoreCase)&&Path.IsPathFullyQualified(path))
                    result[game]=MotionBinding.Cached(cache,path,morph.Revision,matrices);
        return result;
    }
    internal static Dictionary<string,string>? RefitTargets(string cache,IReadOnlyDictionary<string,string> files,BodyGeometryMorph? morph,ushort race,Func<string,string> resolve,Func<IReadOnlyDictionary<string,string>,Dictionary<string,string>>? publishable=null)
    {
        // Compare Penumbra's winners with the same published paths as SyncBody.
        // Keep private working paths as solver targets so shape/cache identity
        // stays consistent with wardrobe capture and existing generated fits.
        var targets=Apply(cache,files,morph);
        var published=publishable?.Invoke(targets)??targets;
        if(!VanillaToAetherform.Supplies("_top",race,published,resolve)||!VanillaToAetherform.Supplies("_dwn",race,published,resolve))return null;
        foreach(string part in new[]{"_glv","_sho"})
            if(!VanillaToAetherform.Supplies(part,race,published,resolve))targets.Remove(part);
        return targets;
    }
}
