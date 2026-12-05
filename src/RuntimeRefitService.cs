using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Aetherform.Geometry;
using Dalamud.Plugin.Services;

namespace Aetherform;

// Registration snapshots are immutable for a worker and participate in its cache key.
internal sealed class RuntimeRefitService : IDisposable
{
    internal sealed record Registration(string Model,string SourceSha256,string Analysis,string Pipeline);
    internal sealed record Entry(string Revision,string Python,string Backend,string[] PythonPaths,Registration? Registration);
    private readonly string config;
    private readonly string pluginDirectory;
    private readonly Action<string> warning;
    private Dictionary<string,Entry> entries=[];
    private string revision="";
    private long checkedAt;
    private readonly RuntimeBackendBootstrap bootstrap;
    internal string Generation=>revision;
    private static readonly string SolverRevision=typeof(GarmentFit).Assembly.ManifestModule.ModuleVersionId.ToString();
    internal RuntimeRefitService(string config,Action<string> warning):this(config,warning,Path.GetDirectoryName(typeof(RuntimeRefitService).Assembly.Location)??AppContext.BaseDirectory){}
    internal RuntimeRefitService(string config,Action<string> warning,string pluginDirectory){this.config=config;this.pluginDirectory=Path.GetFullPath(pluginDirectory);this.warning=warning;bootstrap=new(config,warning);Poll();}
    public void Dispose()=>bootstrap.Dispose();
    private static string Hash(byte[] value)=>Convert.ToHexStringLower(SHA256.HashData(value));
    private static string Hash(string value)=>Hash(Encoding.UTF8.GetBytes(value));
    internal Entry Get(string gamePath)=>entries.GetValueOrDefault(Path.GetFileNameWithoutExtension(gamePath))??new(SolverRevision,"","",[],null);
    internal void Poll()
    {
        long now=Environment.TickCount64;if(now-checkedAt<5000)return;checkedAt=now;
        string next=SolverRevision;var found=new Dictionary<string,Entry>();
        try
        {
            string settings=Path.Combine(config,"runtime-refit.json");
            if(!File.Exists(settings))settings=Path.Combine(pluginDirectory,"runtime-refit.json");
            settings=bootstrap.ReadySettings(settings)??"";
            if(File.Exists(settings))
            {
                byte[] bytes=File.ReadAllBytes(settings);using var doc=JsonDocument.Parse(bytes);var root=doc.RootElement;
                string Resolve(string path)=>Path.GetFullPath(Path.Combine(Path.GetDirectoryName(settings)!,path));
                string backend=Resolve(root.GetProperty("backendRoot").GetString()!);
                string python=Resolve(root.GetProperty("python").GetString()!);
                string[] paths=root.GetProperty("pythonPaths").Deserialize<string[]>()!.Select(Resolve).ToArray();
                string index=Resolve(root.GetProperty("index").GetString()!);byte[] indexBytes=File.ReadAllBytes(index);
                // Code changes must invalidate installed options even if the registration stays the same.
                string code=string.Join("",Directory.EnumerateFiles(backend,"*.py").Order().Select(p=>Hash(File.ReadAllBytes(p))));
                next=Hash(SolverRevision+Hash(bytes)+Hash(indexBytes)+code);
                using var registrations=JsonDocument.Parse(indexBytes);
                foreach(var row in registrations.RootElement.GetProperty("entries").EnumerateArray())
                {
                    var entry=new Registration(row.GetProperty("model").GetString()!,row.GetProperty("sourceSha256").GetString()!,
                        Path.GetFullPath(Path.Combine(backend,row.GetProperty("analysis").GetString()!)),Path.GetFullPath(Path.Combine(backend,row.GetProperty("pipeline").GetString()!)));
                    string stamp=Hash(File.ReadAllBytes(entry.Analysis))+Hash(File.ReadAllBytes(entry.Pipeline));
                    using var bundle=JsonDocument.Parse(File.ReadAllBytes(entry.Analysis));
                    foreach(var payload in bundle.RootElement.GetProperty("files").EnumerateObject())
                    {
                        string file=payload.Value.GetProperty("path").GetString()!;
                        if(!Path.IsPathRooted(file))file=Path.Combine(Path.GetDirectoryName(entry.Analysis)!,file);
                        var info=new FileInfo(file);stamp+=info.Exists?file+info.Length+info.LastWriteTimeUtc.Ticks:file+"missing";
                    }
                    found.Add(entry.Model,new(Hash(next+stamp),python,backend,paths,entry));
                }
                next=Hash(next+string.Join("",found.OrderBy(p=>p.Key).Select(p=>p.Value.Revision)));
            }
        }
        catch(Exception ex){next=Hash(SolverRevision+"declined:"+ex.Message);found.Clear();if(next!=revision)warning("Runtime refit registration declined: "+ex.Message);}
        entries=found;revision=next;
    }

    internal byte[] Generate(Entry? entry,string gamePath,byte[] source,string slot,ushort race,
        Dictionary<string,string> originals,Dictionary<string,string> targets,string[] legOptions,
        byte[]? deformer,byte[]? skeleton,string bindings,GarmentClassification? classification,IPluginLog log,
        string chestOption,string legOption,CancellationToken token)
    {
        byte[] Fallback(){token.ThrowIfCancellationRequested();return GarmentFit.Generate(source,slot,race,originals,targets,legOptions,deformer,skeleton,bindings,classification,log,chestOption,legOption);}
        bootstrap.Request(Path.GetFileNameWithoutExtension(gamePath),Hash(source));
        if(entry?.Registration is not {} registration||race!=201||slot is not ("_top" or "_dwn")||Hash(source)!=registration.SourceSha256)return Fallback();
        string job=Path.Combine(config,"runtime-refit-jobs",Guid.NewGuid().ToString("N"));Directory.CreateDirectory(job);
        try
        {
            token.ThrowIfCancellationRequested();string input=Path.Combine(job,registration.Model+".mdl");File.WriteAllBytes(input,source);
            using var pipeline=JsonDocument.Parse(File.ReadAllBytes(registration.Pipeline));
            string nativeBodies=Path.Combine(job,"native-bodies.json");
            string inspect=Path.Combine(job,"inspect.json");File.WriteAllText(inspect,JsonSerializer.Serialize(new{targets,legOptions,output=nativeBodies}));
            AnalyzedWriter.InspectBodies(inspect);
            var request=new{schema=1,model=registration.Model,source=input,mode="runtime",density=1,nativeParent=true,output=Path.Combine(job,"output"),
                analysis=registration.Analysis,pipeline=pipeline.RootElement,
                legacy=new{library=Path.GetDirectoryName(typeof(GarmentFit).Assembly.Location),dalamudDirectory=Path.GetDirectoryName(typeof(IPluginLog).Assembly.Location),
                    originals,targets,legOptions,chestOption,legOption,race,slot,nativeBodies}};
            string requestPath=Path.Combine(job,"request.json");File.WriteAllText(requestPath,JsonSerializer.Serialize(request));
            var start=new ProcessStartInfo(entry.Python){WorkingDirectory=entry.Backend,UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,RedirectStandardError=true};
            foreach(string argument in new[]{"-u",Path.Combine(entry.Backend,"run_refit.py"),"run",requestPath})start.ArgumentList.Add(argument);
            start.Environment["PYTHONPATH"]=string.Join(Path.PathSeparator,entry.PythonPaths);start.Environment["OPENBLAS_NUM_THREADS"]="1";start.Environment["OMP_NUM_THREADS"]="1";
            string native=Path.GetFullPath(Path.Combine(entry.Backend,"..","native"));
            if(Directory.Exists(native))start.Environment["PATH"]=native+Path.PathSeparator+Environment.GetEnvironmentVariable("PATH");
            using var process=Process.Start(start)??throw new IOException("Cannot start analyzed refit helper");
            var stdout=process.StandardOutput.ReadToEndAsync();var stderr=process.StandardError.ReadToEndAsync();
            using var cancel=token.Register(()=>{try{if(!process.HasExited)process.Kill(true);}catch(InvalidOperationException){}});
            process.WaitForExitAsync(token).GetAwaiter().GetResult();
            string transcript=stdout.GetAwaiter().GetResult()+stderr.GetAwaiter().GetResult();token.ThrowIfCancellationRequested();
            string diagnostics=Path.Combine(config,"runtime-refit-diagnostics");Directory.CreateDirectory(diagnostics);
            string diagnostic=Path.Combine(diagnostics,Path.GetFileName(registration.Model)+".log");
            File.WriteAllText(diagnostic,transcript.Length>65536?transcript[^65536..]:transcript);
            if(process.ExitCode!=0)throw new IOException("Analyzed helper failed; see "+diagnostic);
            using var result=JsonDocument.Parse(File.ReadAllBytes(Path.Combine(job,"output","result.json")));var value=result.RootElement;
            if(value.GetProperty("status").GetString()=="native-export-payload")
            {
                string payload=Path.GetFullPath(value.GetProperty("nativePayload").GetString()!);
                if(!payload.StartsWith(Path.GetFullPath(job)+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))throw new InvalidDataException("Native payload escaped its job folder");
                token.ThrowIfCancellationRequested();AnalyzedWriter.Write(payload);token.ThrowIfCancellationRequested();
                using var emitted=JsonDocument.Parse(File.ReadAllBytes(Path.Combine(job,"output","native","native-report.json")));var nativeReport=emitted.RootElement;
                string modelPath=Path.Combine(job,"output","native","fit.mdl");byte[] bytes=File.ReadAllBytes(modelPath);
                if(Hash(bytes)!=nativeReport.GetProperty("outputSha256").GetString()||Hash(source)!=nativeReport.GetProperty("sourceSha256").GetString()||!nativeReport.GetProperty("readback").GetProperty("weightsAndSubmeshMasksVerified").GetBoolean())throw new InvalidDataException("Native parent output failed verification");
                token.ThrowIfCancellationRequested();return bytes;
            }
            if(value.GetProperty("status").GetString()!="exported-game-model")throw new InvalidDataException("Helper did not produce a native model");
            string final=Path.GetFullPath(value.GetProperty("finalModel").GetString()!);
            if(!final.StartsWith(Path.GetFullPath(job)+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))throw new InvalidDataException("Helper output escaped job folder");
            byte[] model=File.ReadAllBytes(final);
            if(Hash(model)!=value.GetProperty("outputSha256").GetString()||Hash(source)!=value.GetProperty("sourceSha256").GetString())throw new InvalidDataException("Helper output/input hash mismatch");
            token.ThrowIfCancellationRequested();return model;
        }
        catch(OperationCanceledException){throw;}
        catch(Exception ex){log.Warning("[Aetherform] Analyzed refit declined for {Path}; using established solver: {Reason}",gamePath,ex.GetBaseException().Message);return Fallback();}
        finally
        {
            // Large intermediate meshes belong to a single job, never the fit cache.
            try{Directory.Delete(job,true);}catch(IOException){}catch(UnauthorizedAccessException){}
        }
    }
}
