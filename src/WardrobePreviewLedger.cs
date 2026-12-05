using System.Text.Json;

namespace Aetherform;

// Only IDs returned by CreateTemporaryCollection enter this journal. Never enumerate
// or delete persistent collections by a name/prefix, including user-created names.
internal sealed class WardrobePreviewLedger(string path)
{
    private readonly HashSet<Guid> owned=File.Exists(path)
        ?JsonSerializer.Deserialize<Guid[]>(File.ReadAllText(path))!.Where(id=>id!=Guid.Empty).ToHashSet():[];
    internal Guid[] Owned=>owned.ToArray();
    internal void Track(Guid id)
    {
        if(id==Guid.Empty)throw new InvalidDataException("An empty collection cannot be owned by the preview.");
        owned.Add(id);Save();
    }
    internal void Delete(Guid id,Action<Guid> delete)
    {
        if(!owned.Contains(id))throw new InvalidOperationException("The preview does not own this temporary collection.");
        delete(id); // Failure leaves the ID journalled for retry, including after reload.
        owned.Remove(id);Save();
    }
    private void Save()
    {
        if(owned.Count==0){File.Delete(path);File.Delete(path+".tmp");return;}
        File.WriteAllText(path+".tmp",JsonSerializer.Serialize(owned));File.Move(path+".tmp",path,true);
    }
}
