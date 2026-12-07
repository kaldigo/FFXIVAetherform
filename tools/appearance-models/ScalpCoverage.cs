using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using Penumbra.GameData.Files;

internal static class ScalpCoverage
{
    internal static void Export(string catalogue, string nativeRoot, string outputRoot)
    {
        Directory.CreateDirectory(outputRoot);
        using var archive = ZipFile.OpenRead(catalogue);
        using var manifest = JsonDocument.Parse(archive.GetEntry("appearance.json")!.Open());
        var rows = new List<object>();
        foreach (var entry in manifest.RootElement.GetProperty("Models").EnumerateObject())
        {
            if (!entry.Name.Contains("/obj/hair/")) continue;
            byte[] source = File.ReadAllBytes(Path.Combine(nativeRoot, entry.Name));
            using var patch = archive.GetEntry(entry.Value.GetProperty("Patch").GetString()!)!.Open();
            byte[] authored = HiddenEarRanges.Apply(source, patch);
            if (Hash(source) != entry.Value.GetProperty("SourceHash").GetString()
                || Hash(authored) != entry.Value.GetProperty("ResultHash").GetString())
                throw new InvalidDataException("Source model hash differs: " + entry.Name);
            var before = new MdlFile(source);
            var after = new MdlFile(authored);
            byte[] table = MemoryMarshal.AsBytes(after.SubMeshes.AsSpan()).ToArray();
            int tableOffset = authored.AsSpan().IndexOf(table);
            if (tableOffset < 0 || authored.AsSpan(tableOffset + 1).IndexOf(table) >= 0)
                throw new InvalidDataException("Submesh table is not unique: " + entry.Name);
            string path = Path.GetFullPath(Path.Combine(outputRoot, Path.GetFileName(entry.Name)));
            File.WriteAllBytes(path, authored);
            var meshes = new List<object>();
            for (int lod = 0; lod < before.LodCount; lod++)
            {
                for (int local = 0; local < before.Lods[lod].MeshCount; local++)
                {
                    int id = after.Lods[lod].MeshIndex + local;
                    var mesh = after.Meshes[id];
                    var old = before.Meshes[before.Lods[lod].MeshIndex + local];
                    if (old.VertexCount != mesh.VertexCount || old.SubMeshCount != mesh.SubMeshCount
                        || before.Materials[old.MaterialIndex] != after.Materials[mesh.MaterialIndex])
                        throw new InvalidDataException("Original hair mesh correspondence changed: " + entry.Name);
                    var parts = Enumerable.Range(0, old.SubMeshCount).Select(i => new
                    {
                        id = (int)mesh.SubMeshIndex + i,
                        offset = (int)after.SubMeshes[mesh.SubMeshIndex + i].IndexOffset,
                        count = (int)before.SubMeshes[old.SubMeshIndex + i].IndexCount,
                        mask = before.SubMeshes[old.SubMeshIndex + i].AttributeIndexMask,
                        hidden = after.SubMeshes[mesh.SubMeshIndex + i].IndexCount == 0,
                    }).ToArray();
                    // Materialize within this LOD: deferred enumeration would capture the loop index.
                    var fields = after.VertexDeclarations[id].VertexElements.Where(v => v.Stream < 3 && v.UsageIndex == 0)
                        .Select(v => new
                        {
                            usage = (int)v.Usage, type = (int)v.Type,
                            offset = BitConverter.ToUInt32(authored, 16 + 4 * lod) + mesh.VertexBufferOffset(v.Stream) + v.Offset,
                            stride = mesh.VertexBufferStride(v.Stream),
                        }).ToArray();
                    uint indexBuffer = BitConverter.ToUInt32(authored, 28 + 4 * lod);
                    var shapeTargets = new HashSet<int>();
                    var shapeVertices = new HashSet<int>();
                    foreach (var shape in after.Shapes)
                    {
                        for (int si = shape.ShapeMeshStartIndex[lod]; si < shape.ShapeMeshStartIndex[lod] + shape.ShapeMeshCount[lod]; si++)
                        {
                            var shapeMesh = after.ShapeMeshes[si];
                            if (shapeMesh.MeshIndexOffset != mesh.StartIndex) continue;
                            for (uint vi = shapeMesh.ShapeValueOffset; vi < shapeMesh.ShapeValueOffset + shapeMesh.ShapeValueCount; vi++)
                            {
                                int index = checked((int)(mesh.StartIndex + after.ShapeValues[vi].BaseIndicesIndex));
                                shapeTargets.Add(index);
                                shapeVertices.Add(BitConverter.ToUInt16(authored, checked((int)indexBuffer + index * 2)));
                            }
                        }
                    }
                    meshes.Add(new { lod, id, vertices = mesh.VertexCount, indexBuffer, fields, parts, shapeTargets = shapeTargets.Order().ToArray(), shapeVertices = shapeVertices.Order().ToArray() });
                }
            }
            rows.Add(new { game = entry.Name, path, tableOffset, attributes = after.Attributes, meshes });
        }
        File.WriteAllText(Path.Combine(outputRoot, "meshes.json"), JsonSerializer.Serialize(rows));
        Console.WriteLine($"Exported {rows.Count} source-matched hair models for scalp coverage analysis.");
    }
    private static string Hash(byte[] bytes) => Convert.ToHexStringLower(SHA256.HashData(bytes));
}
