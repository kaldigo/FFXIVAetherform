using System.IO.Compression;
using System.Text.Json.Nodes;

namespace Aetherform;

// Keep the installed directory and identity. Only package-owned files are replaced;
// the old metadata stays active until every new asset is in place.
internal sealed class BodyModUpdate : IDisposable
{
    private readonly string directory, backup;
    private readonly List<(string Target, string? Saved)> changed = [];
    private bool finished;
    internal bool CatalogueOnly {get;private set;}
    private BodyModUpdate(string directory, string backup) { this.directory = directory; this.backup = backup; }

    internal static BodyModUpdate Apply(string package, string root, string mod, string staging, CancellationToken token,PresetBook? presets=null)
    {
        root = Path.GetFullPath(root);
        string directory = Path.GetFullPath(Path.Combine(root, mod));
        if (!directory.StartsWith(root.TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase) ||
            !string.Equals(Path.GetDirectoryName(directory), root.TrimEnd(Path.DirectorySeparatorChar), StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException("Invalid installed body directory.");
        string metadata = Path.Combine(directory, "meta.json");
        var previous = JsonNode.Parse(File.ReadAllBytes(metadata))!.AsObject();
        if (previous["Name"]?.GetValue<string>() != "Aetherform") throw new InvalidDataException("The installed directory is not an Aetherform body.");
        var transaction = new BodyModUpdate(directory, Path.Combine(staging, "body-update-" + Guid.NewGuid().ToString("N")));
        Directory.CreateDirectory(transaction.backup);
        try
        {
            transaction.Preserve(transaction.Target(ManagedBody.FileName));
            using var zip = ZipFile.OpenRead(package);
            var entry = zip.GetEntry("meta.json") ?? throw new InvalidDataException("Missing body metadata.");
            using var reader = new StreamReader(entry.Open());
            var meta = JsonNode.Parse(reader.ReadToEnd())!.AsObject();
            if (meta["Name"]?.GetValue<string>() != "Aetherform") throw new InvalidDataException("Unexpected body package.");
            BodySetup.RequireSlots(meta);
            var nails=NailExtension.Apply(meta);
            BodySelection.EnsureReplacementOptions(meta);
            if (previous["Identifier"] != null) meta["Identifier"] = previous["Identifier"]!.DeepClone();
            // An imported managed body can arrive without its private catalogue.
            // A matching verified package can restore it without replacing the
            // active manifest, group IDs, collection settings or prepared assets.
            var record=transaction.Target(ManagedBody.FileName);
            if(!File.Exists(record)&&ManagedBody.IsManaged(previous)&&
                previous["Version"]?.GetValue<string>() is {} installed&&installed==meta["Version"]?.GetValue<string>())
            {
                if(!BodySetup.RequiredSlots(meta))throw new InvalidDataException("Body package has incomplete options.");
                token.ThrowIfCancellationRequested();
                ManagedBody.Write(record,ManagedBody.Record(ManagedBody.Clean(meta),presets??new PresetBook()));
                transaction.CatalogueOnly=true;
                return transaction;
            }
            // Validate the complete archive before touching the installed mod.
            var files = zip.Entries.Where(e => !e.FullName.EndsWith('/')).ToArray();
            var paths = files.ToDictionary(e => e, e => transaction.Target(e.FullName));
            if (paths.Values.Distinct(StringComparer.OrdinalIgnoreCase).Count() != paths.Count) throw new InvalidDataException("Duplicate body asset path.");
            foreach (var file in files.Where(e => e.FullName != "meta.json"))
            {
                token.ThrowIfCancellationRequested();
                using var data = file.Open(); transaction.Replace(paths[file], data);
            }
            foreach(var (name,bytes) in nails){token.ThrowIfCancellationRequested();using var data=new MemoryStream(bytes);transaction.Replace(transaction.Target(name),data);}
            token.ThrowIfCancellationRequested();
            using var json = new MemoryStream(System.Text.Encoding.UTF8.GetBytes(meta.ToJsonString()));
            transaction.Replace(metadata, json);
            return transaction;
        }
        catch { transaction.Rollback(); transaction.Dispose(); throw; }
    }

    private string Target(string relative)
    {
        string path = Path.GetFullPath(Path.Combine(directory, relative.Replace('/', Path.DirectorySeparatorChar)));
        if (!path.StartsWith(directory + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException("Body asset escapes the installed directory.");
        for (string? parent = Path.GetDirectoryName(path); parent != null && parent.StartsWith(directory, StringComparison.OrdinalIgnoreCase); parent = Path.GetDirectoryName(parent))
            if (Directory.Exists(parent) && (File.GetAttributes(parent) & FileAttributes.ReparsePoint) != 0) throw new InvalidDataException("Body asset traverses a linked directory.");
        if (File.Exists(path) && (File.GetAttributes(path) & FileAttributes.ReparsePoint) != 0) throw new InvalidDataException("Body asset is a linked file.");
        return path;
    }

    private void Preserve(string target)
    {
        string? saved=null;
        if(File.Exists(target)){saved=Path.Combine(backup,changed.Count.ToString());Aether.IO.AtomicFile.Copy(target,saved,overwrite:false);}
        changed.Add((target,saved));
    }
    private void Replace(string target, Stream input)
    {
        string? saved = null;
        if (File.Exists(target)) { saved = Path.Combine(backup, changed.Count.ToString()); Aether.IO.AtomicFile.Copy(target,saved,overwrite:false); }
        changed.Add((target, saved));
        Directory.CreateDirectory(Path.GetDirectoryName(target)!);
        Aether.IO.AtomicFile.Write(target,input.CopyTo);
    }

    internal void Complete(Action reload,Action? recover=null)
    {
        try { reload(); finished = true; }
        catch { Rollback(); (recover ?? reload)(); throw; }
    }
    private void Rollback()
    {
        foreach (var (target, saved) in changed.AsEnumerable().Reverse())
            if (saved == null) Aether.IO.AtomicFile.Delete(target); else Aether.IO.AtomicFile.Copy(saved,target);
        changed.Clear(); finished = true;
    }
    public void Dispose()
    {
        if (!finished) Rollback();
        if (Directory.Exists(backup)) Directory.Delete(backup, true);
    }
}
