using Lumina;
using Lumina.Data.Files;
using System.Text;
using System.Text.Json;

namespace Aetherform;

internal static class RefitIndexMaps
{
    // The model material table defines the same slot order used by native_reference.
    internal static object[] Capture(GameData game, string[] materialPaths, string assets, Action<string> warn)
    {
        var result = new List<object>();
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(assets, "materials.json")));
        int slot = -1;
        foreach (var row in document.RootElement.EnumerateArray())
        {
            slot++;
            var name = Path.GetFileName(row.GetProperty("path").GetString());
            var path = materialPaths.FirstOrDefault(x => string.Equals(Path.GetFileName(x), name, StringComparison.OrdinalIgnoreCase));
            if (path == null) continue;
            try
            {
                var material = game.GetFile<MtrlFile>(path);
                if (material == null) continue;
                foreach (var texture in material.TextureOffsets)
                {
                    int start = texture.Offset;
                    if (start >= material.Strings.Length) continue;
                    int end = Array.IndexOf(material.Strings, (byte)0, start);
                    if (end <= start) continue;
                    string file = Encoding.UTF8.GetString(material.Strings, start, end - start);
                    if (!file.EndsWith("_id.tex", StringComparison.OrdinalIgnoreCase)) continue;
                    var map = game.GetFile<TexFile>(file);
                    if (map == null) continue;
                    int width = map.Header.Width, height = map.Header.Height;
                    if (width is < 1 or > 8192 || height is < 1 or > 8192) continue;
                    byte[] bgra = map.ImageData;
                    if (bgra.Length != width * height * 4) continue;
                    Aether.IO.AtomicFile.WriteAllBytes(Path.Combine(assets, $"index-{slot}.bgra"), bgra);
                    result.Add(new { slot, width, height });
                    break;
                }
            }
            catch (Exception ex) when (ex is not OutOfMemoryException and not OperationCanceledException)
            {
                warn($"Could not read index texture for {path}. Using geometric contours. {ex.Message}");
            }
        }
        return result.ToArray();
    }
}
