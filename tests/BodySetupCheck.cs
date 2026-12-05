using System.Net;
using System.Security.Cryptography;
using Aetherform;

internal static class BodySetupCheck
{
    private sealed class Server(byte[] content) : HttpMessageHandler
    {
        internal int Calls;
        internal byte[] Content = content;
        internal HttpStatusCode Status = HttpStatusCode.OK;
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken token)
        {
            Calls++;
            return Task.FromResult(new HttpResponseMessage(Status) { Content = new ByteArrayContent(Content) });
        }
    }

    private static void Check(bool condition, string message)
    {
        if (!condition) throw new Exception(message);
    }

    internal static async Task Run()
    {
        Check(!BodySetup.IsCurrentVersion("0.3.0"), "Old body was accepted as current.");
        Check(BodySetup.IsCurrentVersion(BodySetup.Version), "Current body was rejected.");
        Check(BodySetup.IsCurrentVersion("9.0.0"), "Newer body would be downgraded.");
        Check(!BodySetup.IsCurrentVersion(null) && !BodySetup.IsCurrentVersion("invalid"), "Unknown version was accepted.");
        Check(BodySetup.Package.Url.Contains("/body-testing-"), "Testing body uses a stable release URL.");
        Check(BodySetup.UpgradeOption("Chest - Smallclothes", "Medium") == "Yiggle - Medium", "Body size was lost during YAS migration.");
        Check(BodySetup.UpgradeOption("Legs - Smallclothes", "Medium - B") == "Yiggle - Medium - B", "Leg variant was lost during YAS migration.");
        Check(BodySetup.UpgradeOption("Chest - Smallclothes", "Yiggle - Small") == "Yiggle - Small", "Existing YAS choice changed.");
        Check(BodySetup.UpgradeOption("Yet Another Skeleton", "Off") == "Animation/General Usage", "Skeleton Off was not migrated to YAS.");
        Check(BodySetup.UpgradeOption("Chest - Smallclothes", "None") == "None", "Slot omission was lost.");

        BodyUpdateCheck.Run();

        byte[] good = [10, 20, 30, 40];
        var release = new BodySetup.Release("0.3.1", "https://body.invalid/Aetherform.pmp", Convert.ToHexStringLower(SHA256.HashData(good)), good.Length);
        using var server = new Server(good);
        using var client = new HttpClient(server);
        string root = Path.Combine(Path.GetTempPath(), "aetherform-body-check-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        string path = Path.Combine(root, "Aetherform.pmp");
        try
        {
            await BodySetup.GetPackage(root, release, client, CancellationToken.None);
            Check(File.ReadAllBytes(path).SequenceEqual(good) && server.Calls == 1, "Missing package was not downloaded.");
            await BodySetup.GetPackage(root, release, client, CancellationToken.None);
            Check(server.Calls == 1, "Valid cached package was downloaded again.");
            File.WriteAllBytes(path, [99, 98, 97, 96]);
            await BodySetup.GetPackage(root, release, client, CancellationToken.None);
            Check(File.ReadAllBytes(path).SequenceEqual(good) && server.Calls == 2, "Same-size stale cache was not replaced.");

            byte[] old = [1, 2];
            foreach (var test in new[] { (Content: new byte[] { 1, 2, 3, 4 }, Status: HttpStatusCode.OK),
                                        (Content: new byte[] { 1, 2, 3, 4, 5 }, Status: HttpStatusCode.OK),
                                        (Content: good, Status: HttpStatusCode.ServiceUnavailable) })
            {
                File.WriteAllBytes(path, old);
                server.Content = test.Content;
                server.Status = test.Status;
                bool failed = false;
                try { await BodySetup.GetPackage(root, release, client, CancellationToken.None); }
                catch (Exception ex) when (ex is InvalidDataException or HttpRequestException) { failed = true; }
                Check(failed && File.ReadAllBytes(path).SequenceEqual(old), "Failed download replaced the existing package.");
                Check(!Directory.EnumerateFiles(root, "*.part").Any(), "Failed download left a partial package.");
            }
            using var stop = new CancellationTokenSource();
            stop.Cancel();
            int calls = server.Calls;
            try { await BodySetup.GetPackage(root, release, client, stop.Token); throw new Exception("Cancelled download continued."); }
            catch (OperationCanceledException) { }
            Check(server.Calls == calls && File.ReadAllBytes(path).SequenceEqual(old), "Cancellation changed the cache.");
            Console.WriteLine("Body version, cache reuse/replacement, checksum/size failures, offline preservation and cancellation checks passed.");
        }
        finally { Directory.Delete(root, true); }
    }
}
