using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Aether.IO;
using XivLiveMesh;

namespace Aetherform.Geometry;

/// <summary>Production bridge between normalized stock gear and the V5 material worker.</summary>
public static class MaterialRefit
{
    public const string Method = "material-v5";
    private const string Template = "chara/equipment/e0000/model/c0101e0000_top.mdl";
    private const string Eqp = "chara/xls/equipmentparameter/equipmentparameter.eqp";
    private const string ExtraTop = "chara/xls/charadb/extra_top.est";
    // The stock reference contains bounding boxes for all 18 standard skirt
    // joints. Only boxes missing from the input are used, never its weights.
    private const string SkirtBounds = "chara/equipment/e6043/model/c0201e6043_top.mdl";
    private sealed record Rig(string[] Names, int[] Parents, float[] Pose);

    public static bool Supports(ShapeRefit? selection, string slot) =>
        selection is { Layout: "female", AnchorBundle: null } && slot is "_top" or "_dwn" or "_glv" or "_sho";

    internal static ulong Parameters(byte[] data, int set)
    {
        ulong control = BitConverter.ToUInt64(data);
        int index = Math.Max(set, 1), block = index / 160;
        ulong flag = 1UL << block;
        if (block >= 64 || (control & flag) == 0) return 0x3fe00070603f00;
        return BitConverter.ToUInt64(data, 8 * (BitOperations.PopCount(control & (flag - 1)) * 160 + index % 160));
    }

    private static Dictionary<string, string> EquipmentParents(int set, ushort race,
        HashSet<string> stock, Func<string, byte[]> game, Dictionary<string, string> roots)
    {
        var est = game(ExtraTop);
        int count = BitConverter.ToInt32(est);
        if (count < 0 || 4L + 6L * count != est.Length) throw new InvalidDataException("Invalid equipment skeleton table");
        foreach (int model in new[] { (int)race, 201, 101 }.Distinct())
        for (int i = 0; i < count; ++i)
        {
            if (BitConverter.ToUInt16(est, 4 + 4*i) != set || BitConverter.ToUInt16(est, 6 + 4*i) != model) continue;
            int id = BitConverter.ToUInt16(est, 4 + 4*count + 2*i);
            if (id == 0) continue;
            var data = game($"chara/human/c{model:D4}/skeleton/top/t{id:D4}/skl_c{model:D4}t{id:D4}.sklb");
            var tree = HavokSkeleton.Read(data)?.ParentMap() ?? throw new InvalidDataException("Invalid equipment skeleton");
            Dictionary<string, string> anchors = new();
            foreach (var name in tree.Keys.Where(k => !stock.Contains(k)))
            {
                var parent = name;
                for (int j = 0; j < tree.Count && !stock.Contains(parent); j++)
                {
                    if (!tree.TryGetValue(parent, out var next) || string.IsNullOrWhiteSpace(next)) break;
                    parent = next;
                }
                if (stock.Contains(parent)) anchors[name] = parent;
                // Some equipment skeletons are standalone trees. Only pass
                // verified roots to the worker, never an arbitrary mesh bone.
                else if (parent.StartsWith("n_ex_", StringComparison.Ordinal) &&
                         tree.TryGetValue(parent, out var root) && string.IsNullOrEmpty(root))
                    roots[name] = parent;
            }
            return anchors;
        }
        return new();
    }

    // ShapeRefit.Prepare already captured unscaled stock, pose matrices,
    // native body references and the actual source snapshot for this job.
    public static string Prepare(string job, ShapeRefit selection, string slot, ushort race,
        object[] visibility, Func<string, byte[]> game, string? checkpoints) =>
        Prepare(job, selection, slot, race, visibility, game, checkpoints, out _);

    public static string Prepare(string job, ShapeRefit selection, string slot, ushort race,
        object[] visibility, Func<string, byte[]> game, string? checkpoints, out bool hidesWaist)
    {
        if (!Supports(selection, slot)) throw new ArgumentException("Unsupported V5 slot or body");
        string path = Path.Combine(job, "request.json");
        var request = JsonNode.Parse(File.ReadAllBytes(path))!.AsObject();
        var snapshot = request["snapshot"]!.GetValue<string>();
        using var source = JsonDocument.Parse(File.ReadAllBytes(snapshot));
        var facts = source.RootElement;
        var tables = facts.GetProperty("tables");
        var hash = facts.GetProperty("sha256").GetString()!;
        string model = Path.GetFileNameWithoutExtension(request["source"]!.GetValue<string>());
        if (model.Length != 14 || model[0] != 'c' || model[5] != 'e' || !model.EndsWith(slot, StringComparison.Ordinal) ||
            !int.TryParse(model.AsSpan(6, 4), out int set))
            throw new InvalidDataException("Invalid equipment model");
        var masks = tables.GetProperty("SubMeshes").EnumerateArray().Select(s => s.GetProperty("AttributeMask").GetUInt32()).ToArray();
        // One cached MDL can back several variants. Solve their union and
        // preserve each original draw's attribute ownership at export.
        int mask = visibility.Length == 0 ? 1023 : 0;
        foreach (var state in visibility) mask |= JsonSerializer.SerializeToElement(state).GetProperty("variantMask").GetInt32() & 1023;
        ulong parameters = Parameters(game(Eqp), set);
        hidesWaist = slot == "_top" && (parameters & 2) != 0; // EQP BodyHideWaist
        var assembly = typeof(MaterialRefit).Assembly;
        const string prefix = "Aetherform.v5.";
        string folder = Path.Combine(job, "v5");
        Directory.CreateDirectory(folder);
        foreach (var name in assembly.GetManifestResourceNames().Where(n => n.StartsWith(prefix, StringComparison.Ordinal)))
        {
            using var stream = assembly.GetManifestResourceStream(name)!;
            AtomicFile.Write(Path.Combine(folder, name[prefix.Length..]), output => stream.CopyTo(output));
        }
        string rigPath = Path.Combine(job, "skeleton.json");
        using (var input = assembly.GetManifestResourceStream("Aetherform.geometry-morph-rig.json")!)
            AtomicFile.Write(rigPath, output => input.CopyTo(output));
        var rig = JsonSerializer.Deserialize<Rig>(File.ReadAllBytes(rigPath))!;
        var joints = rig.Names.ToHashSet();
        if (tables.GetProperty("Bones").EnumerateArray().Any(k => !joints.Contains(k.GetString()!)))
        {
            var roots = new Dictionary<string, string>();
            request["equipmentParents"] = JsonSerializer.SerializeToNode(EquipmentParents(set, race, joints, game, roots));
            if (roots.Count != 0) request["equipmentRoots"] = JsonSerializer.SerializeToNode(roots);
        }
        if (selection.Morph != null)
        {
            var positions = MotionBinding.Positions(rig.Names, rig.Parents, rig.Pose);
            var deltas = MotionBinding.PivotChanges(rig.Names, rig.Parents, positions, selection.Morph.Matrices());
            request["pivotDeltas"] = JsonSerializer.SerializeToNode(rig.Names.Zip(deltas).ToDictionary(
                p => p.First, p => new[] { p.Second.X, p.Second.Y, p.Second.Z }));
        }
        request["checkpoints"] = checkpoints;
        request["runtime"] = job;
        request["cache"] = Path.Combine(job, "body");
        request["geometry"] = selection.Body;
        request["skeleton"] = rigPath;
        request["profile"] = selection.Layout;
        request["sourceModel"] = selection.Race;
        request["bounds"] = Path.Combine(job, "skirt-bounds.mdl");
        request["item"] = JsonSerializer.SerializeToNode(new
        {
            id = model, slot, title = model, path = snapshot, mask, eq = parameters,
            profile = selection.Layout, model = selection.Race, hash,
            nativeEvidence = new { verified = true, sourceHash = hash, submeshMasks = masks }
        });
        AtomicFile.WriteAllText(path, request.ToJsonString());
        return Path.Combine(folder, "worker.py");
    }

    public static byte[] Finish(string job, string slot, byte[] source, JsonElement result,
        Func<string, byte[]> game, CancellationToken token)
    {
        if (result.GetProperty("status").GetString() != "native-export-payload" ||
            result.GetProperty("geometryMethod").GetString() != Method)
            throw new InvalidDataException("Unexpected V5 response");
        string folder = Path.Combine(job, "output");
        string packet = Path.Combine(folder, "job.af5");
        if (!string.Equals(Path.GetFullPath(result.GetProperty("nativePayload").GetString()!), Path.GetFullPath(packet), StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("V5 packet does not belong to this request");
        token.ThrowIfCancellationRequested();
        var template = game(Template);
        var root = Path.Combine(job, "body");
        var torso = Path.Combine(root, "surface");
        foreach (var host in new[] { "_top", "_dwn" })
            AtomicFile.WriteAllBytes(Path.Combine(torso, host + ".mdl"), ShapeModel.Build(template, Path.Combine(torso, host)));
        var donor = Path.Combine(torso, slot + ".mdl");
        if (slot is "_glv" or "_sho")
        {
            int level = result.GetProperty("connections").GetProperty("limb").GetInt32();
            if (level is < 0 or > 2) throw new InvalidDataException("Invalid limb coverage");
            string band = Path.Combine(root, "limbs-" + level);
            donor = Path.Combine(band, slot + ".mdl");
            AtomicFile.WriteAllBytes(donor, ShapeModel.Build(template, Path.Combine(band, slot == "_glv" ? "_top" : "_dwn")));
        }
        if (result.GetProperty("export").GetProperty("needsBounds").GetBoolean())
            AtomicFile.WriteAllBytes(Path.Combine(job, "skirt-bounds.mdl"), game(SkirtBounds));
        var embedded = new Dictionary<string, byte[]>();
        if (result.GetProperty("connections").TryGetProperty("embedded", out var parts))
        {
            foreach (var region in parts.EnumerateArray())
            {
                token.ThrowIfCancellationRequested();
                var part = region.GetString();
                if (part is not ("_dwn" or "_glv" or "_sho") || embedded.ContainsKey(part) ||
                    !(slot == "_top" || (slot == "_dwn" && part == "_sho")))
                    throw new InvalidDataException("Invalid embedded equipment region");
                embedded[part] = part == "_dwn" ? File.ReadAllBytes(Path.Combine(torso, "_dwn.mdl")) :
                    ShapeModel.Build(template, Path.Combine(root, "limbs-0", part == "_glv" ? "_top" : "_dwn"));
            }
        }
        AnalyzedWriter.WriteWithLimbs(packet, embedded.Where(p => p.Key is "_glv" or "_sho").Select(p => p.Value));
        token.ThrowIfCancellationRequested();
        var bytes = File.ReadAllBytes(Path.Combine(folder, "fit.mdl"));
        using var report = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, "native-report.json")));
        var rootReport = report.RootElement;
        var check = rootReport.GetProperty("readback");
        if (Convert.ToHexStringLower(SHA256.HashData(source)) != rootReport.GetProperty("sourceSha256").GetString() ||
            Convert.ToHexStringLower(SHA256.HashData(bytes)) != rootReport.GetProperty("outputSha256").GetString() ||
            !check.GetProperty("weightsAndSubmeshMasksVerified").GetBoolean() ||
            !check.GetProperty("skinUvChannelsVerified").GetBoolean() || !check.GetProperty("skinColoursVerified").GetBoolean() ||
            check.GetProperty("maximumPositionErrorMm").GetDouble() >= .001)
            throw new InvalidDataException("Material export failed model verification");
        if (result.GetProperty("export").GetProperty("skinFaces").GetInt32() == 0)
            bytes = V5Section.Append(Path.Combine(folder, "section.json"), slot, bytes, File.ReadAllBytes(donor));
        if (embedded.Count > 0)
        {
            foreach (var region in result.GetProperty("connections").GetProperty("embeddedSkin").EnumerateArray())
            {
                token.ThrowIfCancellationRequested();
                var part = region.GetString();
                if (part == null || !embedded.Remove(part, out var skin))
                    throw new InvalidDataException("Invalid embedded skin region");
                bytes = V5Section.Append(Path.Combine(folder, "section" + part + ".json"), part, bytes, skin, embedded: true);
            }
        }
        return bytes;
    }
}
