using System.Security.Cryptography;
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

    internal static bool IsCurrentVersion(string? installed) =>
        System.Version.TryParse(installed, out var version) && version >= System.Version.Parse(Version);

    internal static string UpgradeOption(string group, string option)
    {
        if (group == "Yet Another Skeleton" && option == "Off") return "Animation/General Usage";
        if (group.StartsWith("Chest - ", StringComparison.Ordinal) || group.StartsWith("Legs - ", StringComparison.Ordinal) ||
            group.StartsWith("Hands - ", StringComparison.Ordinal) || group.StartsWith("Feet - ", StringComparison.Ordinal))
            return option == "None" || option.StartsWith("Yiggle - ", StringComparison.Ordinal) ? option : "Yiggle - " + option;
        return option;
    }

    public static Task<string> GetPackage(string directory, CancellationToken token)
        => GetPackage(directory, Package, Client, token);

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
            File.Move(temporary, path, true);
            return path;
        }
        finally { File.Delete(temporary); }
    }
}
