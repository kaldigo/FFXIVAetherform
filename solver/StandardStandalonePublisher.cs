using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Aetherform.Geometry;

public static class StandardStandalonePublisher
{
    private static string Hash(byte[] bytes)=>Convert.ToHexStringLower(SHA256.HashData(bytes));
    public static void Build(string source,string destination,string shape,string revision,
        Dictionary<string,List<string>> selected,Func<StandaloneRefit.Model,byte[]> convert,
        CancellationToken token,Action<JsonObject>? augment,string size)
    {
        token.ThrowIfCancellationRequested();string originalRevision=StandaloneRefit.Revision(source);
        var sourceMeta=StandaloneRefit.ReadManifest(source);
        var settings=StandaloneRefit.Defaults(sourceMeta);foreach(var (name,value) in selected)settings[name]=value.ToList();
        var frozen=RefitModLayout.SelectedSource(source,sourceMeta,settings);
        var selectedSource=RefitModLayout.New(sourceMeta["Name"]?.GetValue<string>()??Path.GetFileName(source),StandaloneRefit.Identity(Path.GetFileName(destination)).ToString());
        selectedSource["DefaultData"]=frozen;selectedSource["Groups"]=new JsonArray();
        // Only refit-instruction variants of the selected source can add choices.
        augment?.Invoke(selectedSource);
        JsonObject meta;
        if(Directory.Exists(destination))
        {
            meta=StandaloneRefit.ReadManifest(destination);
            if(meta["Identifier"]?.GetValue<string>()!=StandaloneRefit.Identity(Path.GetFileName(destination)).ToString()||meta["AetherformLayoutVersion"]?.GetValue<int>()!=RefitModLayout.Version)
                throw new IOException("The output folder is not a managed standard refit mod");
            var replacing=RefitModLayout.SizeGroup(meta)["Options"]!.AsArray().OfType<JsonObject>().FirstOrDefault(o=>o["Name"]?.GetValue<string>()==size);
            var previous=RefitModLayout.SourceSettings(meta);
            string Canon(Dictionary<string,List<string>> s)=>JsonSerializer.Serialize(s.OrderBy(p=>p.Key).ToDictionary(p=>p.Key,p=>p.Value.Order().ToArray()));
            if(Canon(previous)!=Canon(settings))throw new IOException("The source configuration changed; existing size fits were preserved");
            if(RefitModLayout.HasSize(meta,size,shape,revision,destination))return;
            if(replacing?["AetherformAssetHashes"] is JsonObject oldHashes)foreach(var row in oldHashes)
                if(File.Exists(Path.Combine(destination,row.Key))&&Hash(File.ReadAllBytes(Path.Combine(destination,row.Key)))!=row.Value!.GetValue<string>())
                    throw new IOException("An existing refit asset was manually edited; it was preserved");
        }
        else meta=RefitModLayout.New((sourceMeta["Name"]?.GetValue<string>()??Path.GetFileName(source))+" — Aetherform",StandaloneRefit.Identity(Path.GetFileName(destination)).ToString());
        string stage=destination+".building-"+Guid.NewGuid().ToString("N");Directory.CreateDirectory(stage);
        try
        {
            var groups=selectedSource["Groups"]!.AsArray().OfType<JsonObject>().ToArray();
            var contexts=new Dictionary<JsonObject,Dictionary<string,List<string>>>();
            contexts[frozen]=settings.ToDictionary(p=>p.Key,p=>p.Value.ToList());
            foreach(var group in groups)
            foreach(var option in group["Options"]!.AsArray().OfType<JsonObject>())
            {
                var context=settings.ToDictionary(p=>p.Key,p=>p.Value.ToList());context[group["Name"]!.GetValue<string>()]=[option["Name"]!.GetValue<string>()];contexts[option]=context;
            }
            var hashes=new JsonObject();
            void CopyPayload(JsonObject payload)
            {
                if(payload["FileSwaps"] is JsonObject swaps&&swaps.Any(p=>StandaloneRefit.IsSupported(p.Key,out _,out _)))
                    throw new InvalidDataException("Equipment model swaps must be resolved before refitting");
                if(payload["Files"] is not JsonObject files)return;
                foreach(var row in files.ToArray())
                {
                    token.ThrowIfCancellationRequested();string path=Path.GetFullPath(Path.Combine(source,row.Value!.GetValue<string>()));
                    byte[] bytes=StandaloneRefit.IsSupported(row.Key,out var slot,out var race)?convert(new(row.Key,path,slot,race,contexts[payload])):File.ReadAllBytes(path);
                    if(bytes.Length==0)throw new InvalidDataException("Empty refit asset: "+row.Key);
                    string relative="files/"+Hash(bytes)+Path.GetExtension(path);string target=Path.Combine(stage,relative);Directory.CreateDirectory(Path.GetDirectoryName(target)!);
                    if(!File.Exists(target))File.WriteAllBytes(target,bytes);files[row.Key]=relative;hashes[relative]=Hash(bytes);
                }
            }
            CopyPayload(frozen);foreach(var group in groups)foreach(var option in group["Options"]!.AsArray().OfType<JsonObject>())CopyPayload(option);
            frozen["AetherformAssetHashes"]=hashes;
            foreach(var oldGroup in meta["Groups"]!.AsArray().OfType<JsonObject>().Where(g=>g["AetherformInstructionGroup"]?.GetValue<bool>()==true).ToArray())meta["Groups"]!.AsArray().Remove(oldGroup);
            // Validate the complete new manifest before publishing any assets.
            RefitModLayout.AddSize(meta,size,frozen,shape,revision);
            foreach(var group in groups)
            {
                if(group["Name"]?.GetValue<string>() is {} name&&name.StartsWith("Aetherform Custom Fits: ",StringComparison.Ordinal))group["Name"]="Custom fits — "+name["Aetherform Custom Fits: ".Length..];
                RefitModLayout.AddInstructionGroup(meta,group);
            }
            if(!Directory.Exists(destination))foreach(var group in RefitModLayout.FrozenImc(sourceMeta,settings))meta["Groups"]!.AsArray().Add(group);
            meta["AetherformSource"]=Path.GetFileName(source);meta["AetherformShape"]=shape;meta["AetherformRevision"]=revision;
            meta["AetherformSourceName"]=sourceMeta["Name"]?.DeepClone();meta["AetherformSourceAuthor"]=sourceMeta["Author"]?.DeepClone();
            if(sourceMeta["Author"] is JsonValue author&&author.GetValue<string>().Length>0)meta["Author"]=author.GetValue<string>()+" / Aetherform";
            meta["AetherformSourceSettings"]=JsonSerializer.SerializeToNode(settings);meta["AetherformStandaloneVersion"]=2;
            meta["AetherformRefittedGamePaths"]=JsonSerializer.SerializeToNode(frozen["Files"]!.AsObject().Select(p=>p.Key).Where(p=>StandaloneRefit.IsSupported(p,out _,out _)).Order());
            if(StandaloneRefit.Revision(source)!=originalRevision)throw new IOException("Source changed during refit publication");
            token.ThrowIfCancellationRequested();RefitModLayout.Write(stage,meta);
            if(!Directory.Exists(destination))Directory.Move(stage,destination);
            else
            {
                // Content-addressed assets never overwrite manual edits. Publish
                // the complete metadata last; old size payloads stay available.
                foreach(var file in Directory.EnumerateFiles(stage,"*",SearchOption.AllDirectories).Where(p=>Path.GetFileName(p)!="meta.json"))
                {
                    string target=Path.Combine(destination,Path.GetRelativePath(stage,file));Directory.CreateDirectory(Path.GetDirectoryName(target)!);
                    Aether.IO.AtomicFile.Copy(file,target,overwrite:false);
                    if(!File.ReadAllBytes(file).SequenceEqual(File.ReadAllBytes(target)))throw new IOException("An exported asset has been edited: "+target);
                }
                RefitModLayout.Write(destination,meta);
            }
        }
        finally{if(Directory.Exists(stage))Directory.Delete(stage,true);}
    }
}
