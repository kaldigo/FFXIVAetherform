using System.Text.Json;
using static Aetherform.Geometry.AnalyzedWriter;

namespace Aetherform.Geometry;

// This transport never quantizes positions, UVs, normals or skin bindings.
// Reconstruct the same records used by the ordinary native writer and verifier.
internal static class PackedDraws
{
    private sealed record Header(Job Job, int[] Counts, Dictionary<string,int>[] Attachments);
    private const int FaceBytes = 16 + 3 * (20 + 17 * 8);

    public static Job Read(string path, JsonSerializerOptions json)
    {
        using var stream = File.OpenRead(path);
        using var reader = new BinaryReader(stream);
        if (!reader.ReadBytes(8).AsSpan().SequenceEqual("AF5DRAW1"u8))
            throw new InvalidDataException("Unsupported native packet.");
        int length = reader.ReadInt32();
        if (length <= 0 || length > 128 * 1024 * 1024 || length > stream.Length-stream.Position)
            throw new InvalidDataException("Invalid native packet header.");
        var header = JsonSerializer.Deserialize<Header>(reader.ReadBytes(length), json)
            ?? throw new InvalidDataException("Missing native header.");
        var draws = header.Job.Meshes;
        if (draws.Length != header.Counts.Length || draws.Any(d => d.Faces.Length != 0) ||
            header.Counts.Any(n => n < 0) ||
            stream.Length-stream.Position != header.Counts.Sum(n => (long)n * FaceBytes))
            throw new InvalidDataException("Draw size mismatch.");

        double Number()
        {
            double d = reader.ReadDouble();
            return double.IsFinite(d) ? d : throw new InvalidDataException("Invalid vertex number.");
        }
        double[] Triple() => [Number(), Number(), Number()];
        bool Flag() => reader.ReadInt32() switch {
            0 => false, 1 => true, _ => throw new InvalidDataException("Invalid draw flag.") };
        int next = 0;
        for (int mesh = 0; mesh < draws.Length; ++mesh)
        {
            var faces = new Face[header.Counts[mesh]];
            for (int j = 0; j < faces.Length; ++j)
            {
                int id = reader.ReadInt32(), submesh = reader.ReadInt32();
                bool shaped = Flag();
                int band = reader.ReadInt32();
                var vertices = new Vertex[3];
                for (int k = 0; k < vertices.Length; ++k)
                {
                    int group = reader.ReadInt32(), face = reader.ReadInt32(), af = reader.ReadInt32();
                    bool skin = Flag();
                    int binding = reader.ReadInt32();
                    if (binding != -1 && (binding != next++ || binding >= header.Attachments.Length))
                        throw new InvalidDataException("Invalid skin attachment.");
                    var bary = Triple();
                    var pos = Triple();
                    var normal = Triple();
                    double[] uv = [Number(), Number()];
                    var body = Triple();
                    var original = Triple();
                    vertices[k] = new Vertex(group, face, bary, pos, normal, uv,
                        af, body, original, original, FittingSkin:skin,
                        ArmWeights:binding < 0 ? null : header.Attachments[binding]);
                }
                faces[j] = new Face(id, submesh, shaped, vertices) { Band = band };
            }
            draws[mesh] = draws[mesh] with { Faces = faces };
        }
        if (stream.Position != stream.Length || next != header.Attachments.Length)
            throw new InvalidDataException("Unconsumed native packet data.");
        return header.Job;
    }
}
