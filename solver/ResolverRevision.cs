using System.Security.Cryptography;

namespace Aetherform.Geometry;

public static class ResolverRevision
{
    public static string Value {get;}=Read("Aetherform.resolver-fingerprint");
    public static string BodyModel {get;}=Read("Aetherform.body-model-fingerprint");
    private static string Read(string name)
    {
        using var source=typeof(ResolverRevision).Assembly.GetManifestResourceStream(name)
            ??throw new InvalidDataException("Missing resolver fingerprint.");
        return Convert.ToHexStringLower(SHA256.HashData(source));
    }
}
