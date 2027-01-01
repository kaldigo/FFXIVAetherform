using System.Security.Cryptography;

namespace Aetherform.Geometry;

public static class ResolverRevision
{
    public static string Value {get;}=ForGeometry(Read("Aetherform.resolver-fingerprint"));

    // The .4 release included storage code in its cache key. Keep that key
    // only for the identical set of geometry inputs. Other builds and any
    // future geometry changes use their own fingerprint without translation.
    internal static string ForGeometry(string fingerprint)=>fingerprint switch
    {
        "32cfa4fb2a7dcdc9d0f0d332a216ed869d50cb2a89cba037f6425892d346eaab" =>
            "a51ea699617da8b0da5cf63a518aeee1d649b248bc5cef001ac8d576edfe087c",
        _=>fingerprint
    };

    public static string BodyModel {get;}=Read("Aetherform.body-model-fingerprint");
    private static string Read(string name)
    {
        using var source=typeof(ResolverRevision).Assembly.GetManifestResourceStream(name)
            ??throw new InvalidDataException("Missing resolver fingerprint.");
        return Convert.ToHexStringLower(SHA256.HashData(source));
    }
}
