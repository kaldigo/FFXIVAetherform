using System.Text.Json;
using Lumina;

using var game = new GameData(args[0]);
var paths = JsonSerializer.Deserialize<string[]>(File.ReadAllBytes(args[1]))!;
int extracted=0;
foreach (string path in paths)
{
    string target = Path.GetFullPath(Path.Combine(args[2], path));
    if (!target.StartsWith(Path.GetFullPath(args[2]) + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException(path);
    byte[]? bytes = game.GetFile(path)?.Data;
    if (bytes == null) { if(args.Contains("--optional"))continue;throw new FileNotFoundException(path); }
    Directory.CreateDirectory(Path.GetDirectoryName(target)!); File.WriteAllBytes(target, bytes);extracted++;
}
Console.WriteLine($"Extracted {extracted} of {paths.Length} requested game assets for recipe preparation.");
