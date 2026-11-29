using System.Security.Cryptography;
using System.Text.Json;
if(args.Length<3) throw new ArgumentException("game-sqpack output-folder game-path...");
using var game=new Lumina.GameData(args[0]);
string output=Path.GetFullPath(args[1]);Directory.CreateDirectory(output);
var rows=new List<object>();var inputs=new List<object>();
foreach(string path in args.Skip(2))
{
    byte[] bytes=(game.GetFile(path)??throw new FileNotFoundException(path)).Data;
    string destination=Path.Combine(output,Path.GetFileName(path));
    if(File.Exists(destination)&&!File.ReadAllBytes(destination).AsSpan().SequenceEqual(bytes))throw new IOException("Existing native extraction differs: "+destination);
    File.WriteAllBytes(destination,bytes);
    string digest=Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
    rows.Add(new{gamePath=path,output=destination,sha256=digest});
    inputs.Add(new{id=Path.GetFileNameWithoutExtension(path),path=destination});
}
var options=new JsonSerializerOptions{WriteIndented=true};
File.WriteAllText(Path.Combine(output,"extraction-receipt.json"),JsonSerializer.Serialize(rows,options));
File.WriteAllText(Path.Combine(output,"decode-inputs.json"),JsonSerializer.Serialize(inputs,options));
Console.WriteLine(JsonSerializer.Serialize(rows,options));
