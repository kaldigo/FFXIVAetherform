using System.Text.Json;

namespace Aetherform;

// A revision is published only after every original catalogue asset is present.
// Do not move files Penumbra may still have open for other collections.
internal static class BodySources
{
    internal static string Snapshot(string body,string destination,CancellationToken token)
    {
        if(Directory.Exists(destination))return destination;
        string stage=destination+"-"+Guid.NewGuid().ToString("N");
        Directory.CreateDirectory(stage);
        try
        {
            var record=Path.Combine(body,ManagedBody.FileName);
            using var json=JsonDocument.Parse(File.ReadAllBytes(record));
            var catalogue=json.RootElement.GetProperty("Catalogue");
            var paths=new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            void Collect(JsonElement node)
            {
                if(node.ValueKind==JsonValueKind.Array)foreach(var child in node.EnumerateArray())Collect(child);
                if(node.ValueKind!=JsonValueKind.Object)return;
                foreach(var field in node.EnumerateObject())
                {
                    if(field.Name=="Files"&&field.Value.ValueKind==JsonValueKind.Object)
                        foreach(var file in field.Value.EnumerateObject())paths.Add(file.Value.GetString()!);
                    else Collect(field.Value);
                }
            }
            Collect(catalogue);
            foreach(var path in paths)
            {
                token.ThrowIfCancellationRequested();
                if(Path.IsPathRooted(path)||path.Contains(':')||path.Split('/','\\').Any(x=>x is ".." or "." or ""))
                    throw new InvalidDataException("Invalid source asset path.");
                var target=Path.Combine(stage,path);
                Directory.CreateDirectory(Path.GetDirectoryName(target)!);
                Aether.IO.AtomicFile.Copy(Path.Combine(body,path),target);
            }
            Aether.IO.AtomicFile.WriteAllText(Path.Combine(stage,"meta.json"),catalogue.GetRawText());
            Directory.Move(stage,destination);
            return destination;
        }
        finally{if(Directory.Exists(stage))Directory.Delete(stage,true);}
    }
}
