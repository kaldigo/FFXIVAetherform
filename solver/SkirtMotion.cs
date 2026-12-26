using System.Diagnostics;
using System.Text.Json;
using Proteus.Services;

namespace Aetherform.Geometry;

/// Apply sampled thigh clearance to packed female skirt vertices before the
/// natural and clearance variants diverge. Never replace the verified model.
public static class SkirtMotion
{
    public static byte[] Apply(byte[] model, string path, string target, string job,
        ProcessStartInfo worker, CancellationToken token)
    {
        var layout=SecondSkinWriter.Parse(model);
        if(!layout.BoneNames.Any(n=>n.StartsWith("j_sk_",StringComparison.Ordinal)))return model;
        RuntimeSource.Inspect(path,Path.Combine(job,"skirt_fit"));
        RuntimeSource.Inspect(target,Path.Combine(job,"skirt_target"));
        using(var data=typeof(SkirtMotion).Assembly.GetManifestResourceStream("Aetherform.skirt_samples.npz")
            ??throw new InvalidDataException("Missing skirt pose samples"))
            Aether.IO.AtomicFile.Write(Path.Combine(job,"skirt_samples.npz"),file=>data.CopyTo(file));
        return Patch(model,job,worker,token,"skirt_motion.py","skirt_rows.json");
    }

    internal static byte[] Patch(byte[] model,string job,ProcessStartInfo worker,CancellationToken token,string script,string output)
    {
        var layout=SecondSkinWriter.Parse(model);
        worker.ArgumentList.Clear();
        foreach(string arg in new[]{"-I","-B",Path.Combine(job,script)})worker.ArgumentList.Add(arg);
        token.ThrowIfCancellationRequested();
        using var process=Process.Start(worker)??throw new IOException("Cannot start skirt movement helper");
        using var stop=token.Register(()=>{try{if(!process.HasExited)process.Kill(true);}catch(InvalidOperationException){}});
        var stdout=process.StandardOutput.ReadToEndAsync();
        var stderr=process.StandardError.ReadToEndAsync();
        process.WaitForExitAsync(token).GetAwaiter().GetResult();
        token.ThrowIfCancellationRequested();
        var log=stdout.GetAwaiter().GetResult()+stderr.GetAwaiter().GetResult();
        if(process.ExitCode!=0)throw new InvalidDataException(log);
        var rows=JsonSerializer.Deserialize<int[][]>(File.ReadAllBytes(Path.Combine(job,output)))
            ??throw new InvalidDataException("Missing skirt weights");
        if(rows.Length==0)return model;
        var result=(byte[])model.Clone();
        foreach(var row in rows)
        {
            if(row.Length!=18)throw new InvalidDataException("Unexpected skirt patch layout");
            int m=row[0],v=row[1];
            if(m<layout.Lod0MeshIndex || m>=layout.Lod0MeshIndex+layout.Lod0MeshCount)
                throw new InvalidDataException("Unexpected skirt mesh");
            int h=layout.MeshStart+36*m;
            if((uint)v>=BitConverter.ToUInt16(model,h) ||
                SecondSkinWriter.IsBodySkinMaterial(layout.MatNames[BitConverter.ToUInt16(model,h+8)]))
                throw new InvalidDataException("Unexpected skirt vertex");
            var palette=layout.BoneTables[BitConverter.ToUInt16(model,h+14)];
            int Address(int usage)
            {
                var field=layout.Decls[m].First(e=>e.Usage==usage && e.UsageIndex==0);
                if(field.Type!=17)throw new InvalidDataException("Expected eight influences");
                return layout.Vb+BitConverter.ToInt32(model,h+20+4*field.Stream)+model[h+32+field.Stream]*v+field.Offset;
            }
            int weights=Address(1),bones=Address(2),total=0;
            for(int k=0;k<8;k++)
            {
                var bone=checked((byte)row[k+10]);
                if(bone>=palette.Length)throw new InvalidDataException("Invalid skirt palette index");
                total+=result[weights+k]=checked((byte)row[k+2]);
                result[bones+k]=bone;
            }
            if(total!=255)throw new InvalidDataException("Invalid skirt weight sum");
        }
        return result;
    }
}
