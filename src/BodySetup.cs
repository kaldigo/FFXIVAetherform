using System.Security.Cryptography;
using System.Text.Json.Nodes;
using System.IO.Compression;
using System.Text.Json;

namespace Aetherform;

internal static class BodySetup
{
    internal sealed record Release(string Version, string Url, string Sha256, long Size);
    internal static readonly Release Package = ReadRelease();
    internal static string Version => Package.Version;
    private static readonly HttpClient Client = new() { Timeout = TimeSpan.FromMinutes(20) };

    private static Release ReadRelease()
    {
        using var stream = typeof(BodySetup).Assembly.GetManifestResourceStream("Aetherform.body-release.json")
            ?? throw new InvalidDataException("Body release information is missing.");
        return JsonSerializer.Deserialize<Release>(stream, new JsonSerializerOptions { PropertyNameCaseInsensitive = true })
            ?? throw new InvalidDataException("Body release information is invalid.");
    }

    internal static bool IsCurrentVersion(string? installed,string? required=null) =>
        System.Version.TryParse(installed, out var version) && version >= System.Version.Parse(required ?? Version);

    internal static Release AcceptRelease(Release candidate,Release minimum)
    {
        if(!System.Version.TryParse(candidate.Version,out var version) || version<System.Version.Parse(minimum.Version) ||
           candidate.Sha256.Length!=64 || !candidate.Sha256.All(Uri.IsHexDigit) || candidate.Size<=0 || candidate.Size>1024L*1024*1024)
            throw new InvalidDataException("Invalid body release descriptor.");
        string prefix=minimum.Url.Contains("/body-testing-",StringComparison.Ordinal)?"body-testing-":"body-";
        if(candidate.Url!=$"https://github.com/kaldigo/FFXIVAetherform/releases/download/{prefix}{candidate.Version}/Aetherform.pmp")
            throw new InvalidDataException("Body release must use its immutable channel asset.");
        return candidate;
    }
    internal static async Task<Release> AvailableRelease(CancellationToken token)
    {
        string channel=Package.Url.Contains("/body-testing-",StringComparison.Ordinal)?"testing":"main";
        using var timeout=CancellationTokenSource.CreateLinkedTokenSource(token);timeout.CancelAfter(TimeSpan.FromSeconds(10));
        using var response=await Client.GetAsync($"https://raw.githubusercontent.com/kaldigo/FFXIVAetherform/{channel}/assets/body-release.json",HttpCompletionOption.ResponseHeadersRead,timeout.Token);
        response.EnsureSuccessStatusCode();
        await using var data=await response.Content.ReadAsStreamAsync(timeout.Token);
        var bytes=new byte[16385];int size=0,read;
        while(size<bytes.Length && (read=await data.ReadAsync(bytes.AsMemory(size),timeout.Token))>0)size+=read;
        if(size==bytes.Length)throw new InvalidDataException("Unexpected body descriptor size.");
        var candidate=JsonSerializer.Deserialize<Release>(bytes.AsSpan(0,size),new JsonSerializerOptions{PropertyNameCaseInsensitive=true}) ?? throw new InvalidDataException("Missing body descriptor.");
        return AcceptRelease(candidate,Package);
    }

    internal static string UpgradeOption(string group, string option)
    {
        if (group == "Yet Another Skeleton" && option == "Off") return "Animation/General Usage";
        if (group.StartsWith("Chest - ", StringComparison.Ordinal) || group.StartsWith("Legs - ", StringComparison.Ordinal) ||
            group.StartsWith("Hands - ", StringComparison.Ordinal) || group.StartsWith("Feet - ", StringComparison.Ordinal))
            return option == "None" || option.StartsWith("Yiggle - ", StringComparison.Ordinal) ? option : "Yiggle - " + option;
        return option;
    }

    internal static bool RequiredSlots(JsonObject meta) => meta["Groups"] is JsonArray groups &&
        groups.OfType<JsonObject>().Where(g => BodyGroup(g["Name"]!.GetValue<string>()))
            .Count() == 8 && groups.OfType<JsonObject>().Where(g => BodyGroup(g["Name"]!.GetValue<string>()))
            .All(g => g["Options"] is JsonArray options && options.Count > 0 && options.OfType<JsonObject>().All(o => o["Name"]?.GetValue<string>() != "None"));

    private static bool BodyGroup(string group) => new[] { "Chest - ", "Legs - ", "Hands - ", "Feet - " }.Any(group.StartsWith);

    internal static void RequireSlots(JsonObject meta)
    {
        foreach (var group in meta["Groups"]!.AsArray().OfType<JsonObject>().Where(g => BodyGroup(g["Name"]!.GetValue<string>())))
        {
            var options = group["Options"]!.AsArray();
            int selected = group["DefaultSettings"]?.GetValue<int>() ?? 0;
            string? name = selected >= 0 && selected < options.Count ? options[selected]?["Name"]?.GetValue<string>() : null;
            foreach (var option in options.OfType<JsonObject>().Where(o => o["Name"]?.GetValue<string>() == "None").ToArray()) options.Remove(option);
            if (options.Count == 0) throw new InvalidDataException("Body group has no usable options.");
            int index = options.Select((o, i) => (o, i)).Where(x => x.o?["Name"]?.GetValue<string>() == name).Select(x => x.i).DefaultIfEmpty(0).First();
            group["DefaultSettings"] = index;
        }
        if (!RequiredSlots(meta)) throw new InvalidDataException("Body package is missing required body selectors.");
    }

    public static Task<string> GetPackage(string directory, CancellationToken token) => GetPackage(directory,Package,token);
    internal static async Task<string> GetPackage(string directory,Release release,CancellationToken token)
    {
        string source = await GetPackage(directory, release, Client, token);
        return await Task.Run(() => PrepareInstallPackage(source, directory, token), token);
    }

    internal static string PrepareInstallPackage(string source, string directory, CancellationToken token)
    {
        string path = Path.Combine(directory, "Aetherform-required-slots.pmp"), temporary = path + "." + Guid.NewGuid().ToString("N") + ".part";
        try
        {
            using (var input = ZipFile.OpenRead(source))
            using (var output = ZipFile.Open(temporary, ZipArchiveMode.Create))
            {
                var metaEntry = input.GetEntry("meta.json") ?? throw new InvalidDataException("Missing body metadata.");
                using var reader = new StreamReader(metaEntry.Open());
                var meta = JsonNode.Parse(reader.ReadToEnd())!.AsObject(); RequireSlots(meta); var nails=NailExtension.Apply(meta); BodySelection.EnsureReplacementOptions(meta);
                foreach (var entry in input.Entries)
                {
                    token.ThrowIfCancellationRequested();
                    if (nails.ContainsKey(entry.FullName)) continue;
                    using var dest = output.CreateEntry(entry.FullName, CompressionLevel.Fastest).Open();
                    if (entry.FullName == "meta.json") { using var text = new StreamWriter(dest); text.Write(meta.ToJsonString()); }
                    else { using var data = entry.Open(); data.CopyTo(dest); }
                }
                foreach(var (name,bytes) in nails){using var dest=output.CreateEntry(name,CompressionLevel.Fastest).Open();dest.Write(bytes);}
            }
            Aether.IO.AtomicFile.Publish(temporary,path); return path;
        }
        finally { File.Delete(temporary); }
    }

    internal static async Task<string> GetPackage(string directory, Release release, HttpClient client, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        Directory.CreateDirectory(directory);
        var path = Path.Combine(directory, "Aetherform.pmp");
        if (File.Exists(path) && new FileInfo(path).Length == release.Size)
        {
            await using var cached = File.OpenRead(path);
            if (Convert.ToHexString(await SHA256.HashDataAsync(cached, token)).Equals(release.Sha256, StringComparison.OrdinalIgnoreCase))
                return path;
        }
        var temporary = path + "." + Guid.NewGuid().ToString("N") + ".part";
        try
        {
            using var response = await client.GetAsync(release.Url, HttpCompletionOption.ResponseHeadersRead, token);
            response.EnsureSuccessStatusCode();
            await using var input = await response.Content.ReadAsStreamAsync(token);
            using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            await using (var output = File.Create(temporary))
            {
                var buffer = new byte[81920];
                int count;
                while ((count = await input.ReadAsync(buffer, token)) != 0)
                {
                    if (output.Length + count > release.Size) throw new InvalidDataException("Unexpected body package size.");
                    sha.AppendData(buffer, 0, count);
                    await output.WriteAsync(buffer.AsMemory(0, count), token);
                }
                if (output.Length != release.Size || !Convert.ToHexString(sha.GetHashAndReset()).Equals(release.Sha256, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("Body package verification failed. Retry the download.");
            }
            Aether.IO.AtomicFile.Publish(temporary,path);
            return path;
        }
        finally { File.Delete(temporary); }
    }
}
