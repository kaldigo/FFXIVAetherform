using System.Numerics;
using System.Text.Json;
using Penumbra.GameData.Files;
using Penumbra.GameData.Files.ModelStructs;
using Lumina.Data.Parsing;
using Mesh=Penumbra.GameData.Files.ModelStructs.MeshStruct;
using static Lumina.Data.Parsing.MdlStructs;

if(args[0]=="--hidden-ear-ranges")
{
    HiddenEarRanges.Check(args[1],args[2],args[3]);
    return;
}
if(args[0]=="--scalp-inputs")
{
    ScalpCoverage.Export(args[1],args[2],args[3]);
    return;
}

string root=Path.GetFullPath(args[0]);
var rows=new List<object>();
foreach(string file in Directory.EnumerateFiles(root,"*.mdl",SearchOption.AllDirectories))
{
    var m=new MdlFile(File.ReadAllBytes(file));int attr=Array.IndexOf(m.Attributes,"atr_top");if(attr<0)continue;
    foreach(var mesh in m.Meshes)
    {
        var parts=m.SubMeshes.Skip(mesh.SubMeshIndex).Take(mesh.SubMeshCount).Where(s=>(s.AttributeIndexMask&(1u<<attr))!=0&&s.IndexCount>0).ToArray();
        if(parts.Length>0)rows.Add(new{file=Path.GetRelativePath(root,file),material=m.Materials[mesh.MaterialIndex],vertices=mesh.VertexCount,triangles=parts.Sum(s=>s.IndexCount)/3});
    }
}
File.WriteAllText(args[1],JsonSerializer.Serialize(rows,new JsonSerializerOptions{WriteIndented=true}));Console.WriteLine($"Inspected {rows.Count} native ear mesh/LOD entries.");
