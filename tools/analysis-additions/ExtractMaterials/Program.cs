using System.Text.Json;
using System.Security.Cryptography;
using Penumbra.GameData.Files;
using var game=new Lumina.GameData(@"D:\Games\SquareEnix\FINAL FANTASY XIV - A Realm Reborn\game\sqpack");
var options=new JsonSerializerOptions{IncludeFields=true,WriteIndented=true};
foreach(var model in new[]{"c0201e6264_top","c0201e0824_dwn"}) {
 string baseDir=Path.GetFullPath(".work/runtime-analysis-additions-20261201");var bytes=File.ReadAllBytes(Path.Combine(baseDir,"vanilla",model+".mdl"));var mdl=new MdlFile(bytes);string output=Path.Combine(baseDir,"materials",model);Directory.CreateDirectory(output);var rows=new List<object>();
 foreach(string name in mdl.Materials){
 string path=name.Contains("b0001_")?"chara/human/c0201/obj/body/b0001/material/v0001/"+name.TrimStart('/'):$"chara/equipment/e{model.Substring(6,4)}/material/v0001/"+name.TrimStart('/');
 var raw=game.GetFile(path)?.Data??throw new Exception(path);var mat=new MtrlFile(raw);var texRows=new List<object>();
 foreach(var texture in mat.Textures){var file=game.GetFile<Lumina.Data.Files.TexFile>(texture.Path)??throw new Exception(texture.Path);string decoded=Path.GetFileNameWithoutExtension(texture.Path)+".bgra";File.WriteAllBytes(Path.Combine(output,decoded),file.ImageData);File.WriteAllBytes(Path.Combine(output,Path.GetFileName(texture.Path)),file.Data);texRows.Add(new{path=texture.Path,width=file.Header.Width,height=file.Header.Height,format=file.Header.Format,sha256=Convert.ToHexStringLower(SHA256.HashData(file.Data)),decoded});}
 var shader=new ShpkFile(game.GetFile("shader/sm5/shpk/"+mat.ShaderPackage.Name)!.Data); var constants=shader.MaterialParamsDefaults?.ToArray()??new byte[shader.MaterialParamsSize]; foreach(var c in mat.ShaderPackage.Constants){var target=shader.GetMaterialParamById(c.Id); if(target is {} t)mat.ShaderPackage.ShaderValues.AsSpan(c.ByteOffset,Math.Min(c.ByteSize,t.ByteSize)).CopyTo(constants.AsSpan(t.ByteOffset));} File.WriteAllBytes(Path.Combine(output,Path.GetFileNameWithoutExtension(path)+".constants"),constants);
 rows.Add(new{path,sha256=Convert.ToHexStringLower(SHA256.HashData(raw)),material=mat,textures=texRows});}
 File.WriteAllText(Path.Combine(output,"materials.json"),JsonSerializer.Serialize(rows,options));File.WriteAllText(Path.Combine(output,"model-hashes.json"),JsonSerializer.Serialize(new{gear=Convert.ToHexStringLower(SHA256.HashData(bytes))}));Console.WriteLine(model+" materials "+rows.Count);
}
