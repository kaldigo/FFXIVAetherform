using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Aetherform.Geometry;
using Dalamud.Plugin.Services;

namespace Aetherform;

// All refit inputs are native captures. V5 can reuse content-addressed analysis.
internal sealed class RuntimeRefitService : IDisposable
{
    internal sealed record Entry(string Revision,string Python,string Backend,string[] PythonPaths,string Pipeline,string GeometryMethod="source-zones-neutral-1x")
    {
        internal Action<string,byte[]?>? SaveLayers {get;init;}
        internal Func<string,byte[]>? ReadGame {get;init;}
        internal ShapeRefit? Selection {get;init;}
        internal Func<string,object[]>? CaptureIndexMaps { get; init; }
    }
    private readonly string config;
    private readonly string pluginDirectory;
    private readonly Func<string,string,object[]>? visibilityStates;
    private readonly Action<string> warning;
    private Entry? backendEntry;
    private string revision="";
    private long checkedAt;
    private readonly RuntimeBackendBootstrap bootstrap;
    internal string Generation=>revision;
    private static readonly string SolverRevision=ResolverRevision.Value;
    internal RuntimeRefitService(string config,Action<string> warning):this(config,warning,Path.GetDirectoryName(typeof(RuntimeRefitService).Assembly.Location)??AppContext.BaseDirectory){}
    internal RuntimeRefitService(string config,Action<string> warning,string pluginDirectory):this(config,warning,pluginDirectory,null){}
    internal RuntimeRefitService(string config,Action<string> warning,string pluginDirectory,Func<string,string,object[]>? visibilityStates){this.config=config;this.pluginDirectory=Path.GetFullPath(pluginDirectory);this.visibilityStates=visibilityStates;this.warning=warning;bootstrap=new(config,warning);Poll();}
    public void Dispose()=>bootstrap.Dispose();
    private static string Hash(byte[] value)=>Convert.ToHexStringLower(SHA256.HashData(value));
    private static string Hash(string value)=>Hash(Encoding.UTF8.GetBytes(value));
    internal Entry Get(string gamePath)=>backendEntry??new(SolverRevision,"","",[],"");
    internal string ShapePython(){bootstrap.Request("shape","");Poll();return backendEntry?.Python??"";}
    internal void Poll()
    {
        long now=Environment.TickCount64;if(now-checkedAt<5000)return;checkedAt=now;
        string next=SolverRevision;Entry? found=null;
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
                string pipeline=Resolve(root.GetProperty("pipeline").GetString()!);byte[] pipelineBytes=File.ReadAllBytes(pipeline);
                // Code changes must invalidate installed options even if the registration stays the same.
                string code=string.Join("",Directory.EnumerateFiles(backend,"*.py").Order().Select(p=>Hash(File.ReadAllBytes(p))));
                next=Hash(SolverRevision+Hash(bytes)+Hash(pipelineBytes)+code);
                using var pipelineSettings=JsonDocument.Parse(pipelineBytes);
                string geometryMethod=pipelineSettings.RootElement.TryGetProperty("resolver",out var resolver)
                    ? resolver.GetString() switch
                    {
                        "ring-v4" => "ring-v4-adaptive",
                        "zones" => "source-zones-neutral-1x",
                        _ => throw new InvalidDataException("Unknown refit resolver.")
                    }
                    : "source-zones-neutral-1x";
                found=new(next,python,backend,paths,pipeline,geometryMethod);
            }
        }
        catch(Exception ex){next=Hash(SolverRevision+"declined:"+ex.Message);found=null;if(next!=revision)warning("Runtime refit unavailable: "+ex.Message);}
        backendEntry=found;revision=next;
    }

    internal byte[] Generate(Entry? entry,string gamePath,byte[] source,string slot,ushort race,
        Dictionary<string,string> originals,Dictionary<string,string> targets,string[] legOptions,
        byte[]? deformer,byte[]? skeleton,string bindings,GarmentClassification? classification,IPluginLog log,
        string chestOption,string legOption,CancellationToken token)
    {
        bootstrap.Request(Path.GetFileNameWithoutExtension(gamePath),Hash(source));
        if(entry==null||entry.Pipeline.Length==0)throw new IOException("The new refit runtime is preparing or unavailable. Retry when it is ready; no old solver was used.");
        byte[] Solve(bool material)=>GenerateCore(entry,gamePath,source,slot,race,originals,targets,legOptions,
            deformer,skeleton,bindings,classification,log,chestOption,legOption,token,material);
        if(entry.ReadGame!=null && MaterialRefit.Supports(entry.Selection,slot))
        {
            try { return Solve(true); }
            catch(Exception ex) when(ex is not (OperationCanceledException or OutOfMemoryException))
            {
                token.ThrowIfCancellationRequested();
                warning($"V5 could not fit {gamePath}. Retrying with V4. {ex.GetBaseException().Message}");
            }
        }
        return Solve(false);
    }

    private byte[] GenerateCore(Entry entry,string gamePath,byte[] source,string slot,ushort race,
        Dictionary<string,string> originals,Dictionary<string,string> targets,string[] legOptions,
        byte[]? deformer,byte[]? skeleton,string bindings,GarmentClassification? classification,IPluginLog log,
        string chestOption,string legOption,CancellationToken token,bool material)
    {
        var selection=entry.Selection;
        byte[] Space(byte[] model,bool back)=>selection?.ConvertRace(model,race,deformer,skeleton,back)??RuntimeSource.RaceSpace(model,race,deformer,skeleton,back);
        var original=source;
        source=Space(source,false);
        string modelName=Path.GetFileNameWithoutExtension(gamePath);
        string diagnosticName=material?modelName+".v5":modelName;
        string job=Path.Combine(config,"runtime-refit-jobs",Guid.NewGuid().ToString("N"));Directory.CreateDirectory(job);
        try
        {
            token.ThrowIfCancellationRequested();string input=Path.Combine(job,modelName+".mdl");Aether.IO.AtomicFile.WriteAllBytes(input,source);
            using var pipeline=JsonDocument.Parse(File.ReadAllBytes(entry.Pipeline));
            var configuration=pipeline.RootElement.Deserialize<Dictionary<string,object>>()!;
            string snapshot=RuntimeSource.Inspect(input,Path.Combine(job,"incoming"));
            configuration["snapshot"]=snapshot;configuration["assets"]=Path.Combine(job,"incoming","materials");
            if (!material && entry.GeometryMethod == "ring-v4-adaptive" && entry.CaptureIndexMaps != null)
                configuration["indexMaps"] = entry.CaptureIndexMaps(Path.Combine(job,"incoming","materials"));
            configuration["densityGroups"]=new[]{slot is "_dwn" or "_sho"?"legs":"top"};
            var visibility=visibilityStates?.Invoke(gamePath,slot)??[];
            configuration["nativeVisibilityStates"]=visibility;
            string nativeBodies=Path.Combine(job,"native-bodies.json");
            string inspect=Path.Combine(job,"inspect.json");Aether.IO.AtomicFile.WriteAllText(inspect,JsonSerializer.Serialize(new{targets,originals,legOptions,output=nativeBodies}));
            AnalyzedWriter.InspectBodies(inspect);
            var request=new{schema=1,model=modelName,source=input,mode="runtime",density=1,nativeParent=true,output=Path.Combine(job,"output"),
                runtimeAnalysis=true,pipeline=configuration,
                legacy=new{library=Path.GetDirectoryName(typeof(GarmentFit).Assembly.Location),dalamudDirectory=Path.GetDirectoryName(typeof(IPluginLog).Assembly.Location),
                    originals,targets,legOptions,chestOption,legOption,race,slot,nativeBodies}};
            string requestPath=Path.Combine(job,"request.json");Aether.IO.AtomicFile.WriteAllText(requestPath,JsonSerializer.Serialize(request));
            var start=new ProcessStartInfo(entry.Python){WorkingDirectory=entry.Backend,UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,RedirectStandardError=true};
            bool hidesWaist=false;
            if(selection==null)
                foreach(string argument in new[]{"-u",Path.Combine(entry.Backend,"run_refit.py"),"run",requestPath})start.ArgumentList.Add(argument);
            else
            {
                string worker=selection.Prepare(job,entry.Backend,snapshot,input,nativeBodies,original,originals,targets,configuration.GetValueOrDefault("indexMaps"));
                if(material)
                {
                    worker=MaterialRefit.Prepare(job,selection,slot,race,visibility,entry.ReadGame!,Path.Combine(config,"v5-checkpoints"),out hidesWaist);
                    start.WorkingDirectory=job;
                }
                foreach(string argument in new[]{"-I","-B","-u",worker,requestPath})start.ArgumentList.Add(argument);
            }
            start.Environment["PYTHONPATH"]=string.Join(Path.PathSeparator,entry.PythonPaths);start.Environment["OPENBLAS_NUM_THREADS"]="1";start.Environment["OMP_NUM_THREADS"]="1";
            string native=Path.GetFullPath(Path.Combine(entry.Backend,"..","native"));
            if(Directory.Exists(native))start.Environment["PATH"]=native+Path.PathSeparator+Environment.GetEnvironmentVariable("PATH");
            using var process=Process.Start(start)??throw new IOException("Cannot start analyzed refit helper");
            var stdout=process.StandardOutput.ReadToEndAsync();var stderr=process.StandardError.ReadToEndAsync();
            using var cancel=token.Register(()=>{try{if(!process.HasExited)process.Kill(true);}catch(InvalidOperationException){}});
            process.WaitForExitAsync(token).GetAwaiter().GetResult();
            string transcript=stdout.GetAwaiter().GetResult()+stderr.GetAwaiter().GetResult();token.ThrowIfCancellationRequested();
            string diagnostics=Path.Combine(config,"runtime-refit-diagnostics");Directory.CreateDirectory(diagnostics);
            string diagnostic=Path.Combine(diagnostics,diagnosticName+".log");
            Aether.IO.AtomicFile.WriteAllText(diagnostic,transcript.Length>65536?transcript[^65536..]:transcript);
            if(process.ExitCode!=0)throw new IOException("Analyzed helper failed; see "+diagnostic);
            using var result=JsonDocument.Parse(File.ReadAllBytes(Path.Combine(job,"output","result.json")));var value=result.RootElement;
            if(value.GetProperty("status").GetString()=="failed")throw new InvalidDataException(value.TryGetProperty("error",out var error)?error.GetString():"Source analysis or refit failed");
            if(material && value.GetProperty("status").GetString()!="native-export-payload")
                throw new InvalidDataException("The material solver did not supply a native model");
            if(value.GetProperty("status").GetString()=="custom-lower")
            {
                if(selection?.AnchorBundle==null || slot!="_dwn" || selection.Layout!="female" ||
                   value.GetProperty("geometryMethod").GetString()!=entry.GeometryMethod)
                    throw new InvalidDataException("Unexpected custom anchor response");
                token.ThrowIfCancellationRequested();
                return Space(CustomLower.Finish(job,targets[slot]),true);
            }
            if(value.GetProperty("status").GetString()=="native-export-payload")
            {
                byte[] bytes;
                if(material)
                {
                    // The field is already generated on the baked rig. A second
                    // V4 transfer here would discard the shared layer weights.
                    bytes=MaterialRefit.Finish(job,slot,source,value,entry.ReadGame!,token);
                }
                else
                {
                    if(!value.TryGetProperty("geometryMethod",out var method)||method.GetString()!=entry.GeometryMethod)throw new InvalidDataException("Worker did not use the configured refit resolver.");
                    string payload=Path.GetFullPath(value.GetProperty("nativePayload").GetString()!);
                    if(!payload.StartsWith(Path.GetFullPath(job)+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))throw new InvalidDataException("Native payload escaped its job folder");
                    token.ThrowIfCancellationRequested();AnalyzedWriter.Write(payload);token.ThrowIfCancellationRequested();
                    using var emitted=JsonDocument.Parse(File.ReadAllBytes(Path.Combine(job,"output","native","native-report.json")));var nativeReport=emitted.RootElement;
                    string modelPath=Path.Combine(job,"output","native","fit.mdl");bytes=File.ReadAllBytes(modelPath);
                    if(Hash(bytes)!=nativeReport.GetProperty("outputSha256").GetString()||Hash(source)!=nativeReport.GetProperty("sourceSha256").GetString()||!nativeReport.GetProperty("readback").GetProperty("weightsAndSubmeshMasksVerified").GetBoolean())throw new InvalidDataException("Native parent output failed verification");
                    token.ThrowIfCancellationRequested();
                    if(selection?.Layout=="female" && (slot is "_top" or "_dwn") && targets.TryGetValue("_dwn",out var lowerBody))
                    {
                        try { bytes=SkirtMotion.Apply(bytes,modelPath,lowerBody,job,start,token); }
                        catch(Exception ex) when(ex is not OperationCanceledException)
                        { warning($"Skirt motion unavailable for {gamePath}: {ex.Message}"); }
                    }
                    if(selection is { Layout:"female", Morph:not null, BindingSource:not null } && slot is "_top" or "_dwn" or "_glv" or "_sho")
                    {
                        try { bytes=MotionBinding.Apply(bytes,selection,slot,job,start,token); }
                        catch(Exception ex) when(ex is not OperationCanceledException)
                        { warning($"Motion binding unavailable for {gamePath}: {ex.Message}"); }
                    }
                }
                if(entry.SaveLayers is {} save && selection!=null && slot is "_top" or "_dwn")
                {
                    try
                    {
                        var layers=LayerDrape.ForOutfit(source,bytes,File.ReadAllBytes(originals["_dwn"]),
                            File.ReadAllBytes(targets["_dwn"]),slot=="_top",value);
                        save(LayerOptions.CacheProfile(layers,hidesWaist),layers.Clearance==null?null:Space(layers.Clearance,true));
                        bytes=layers.Natural??bytes;
                    }
                    catch(Exception ex) when(ex is not OperationCanceledException)
                    { warning($"Layer clearance unavailable for {gamePath}: {ex.Message}"); }
                }
                token.ThrowIfCancellationRequested();return Space(bytes,true);
            }
            if(value.GetProperty("status").GetString()!="exported-game-model")throw new InvalidDataException("Helper did not produce a native model");
            string final=Path.GetFullPath(value.GetProperty("finalModel").GetString()!);
            if(!final.StartsWith(Path.GetFullPath(job)+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))throw new InvalidDataException("Helper output escaped job folder");
            byte[] model=File.ReadAllBytes(final);
            if(Hash(model)!=value.GetProperty("outputSha256").GetString()||Hash(source)!=value.GetProperty("sourceSha256").GetString())throw new InvalidDataException("Helper output/input hash mismatch");
            token.ThrowIfCancellationRequested();return Space(model,true);
        }
        catch(OperationCanceledException){throw;}
        catch(Exception ex)
        {
            try
            {
                string folder=Path.Combine(config,"runtime-refit-diagnostics");Directory.CreateDirectory(folder);
                string receipt=Path.Combine(job,"output","result.json");
                string? worker=File.Exists(receipt)&&new FileInfo(receipt).Length<=65536?File.ReadAllText(receipt):null;
                Aether.IO.AtomicFile.WriteAllText(Path.Combine(folder,diagnosticName+".json"),JsonSerializer.Serialize(new{
                    gamePath,sourceSha256=Hash(source),runtimeRevision=entry.Revision,
                    error=ex.GetBaseException().Message,workerResult=worker,oldSolverUsed=false,
                    attemptedResolver=material?MaterialRefit.Method:entry.GeometryMethod}));
            }
            catch(IOException){}catch(UnauthorizedAccessException){}
            if(material)throw;
            throw new InvalidDataException($"New refit failed for {gamePath}: {ex.GetBaseException().Message}. No old solver was used.",ex);
        }
        finally
        {
            // Large intermediate meshes belong to a single job, never the fit cache.
            try{Directory.Delete(job,true);}catch(IOException){}catch(UnauthorizedAccessException){}
        }
    }
}
