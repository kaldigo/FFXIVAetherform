using System.Diagnostics;
using System.IO.Compression;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Aetherform.Geometry;

namespace Aetherform;

internal sealed class ShapeRuntime
{
    internal sealed record Axis(string Key,string Label,string[] Choices,string Default,bool Surface);
    private sealed record Bank(Dictionary<string,string> Packs,Dictionary<string,Axis[]> Controls);
    private static readonly Bank Data=JsonSerializer.Deserialize<Bank>(typeof(ShapeRuntime).Assembly.GetManifestResourceStream("Aetherform.shapes")!)!;
    internal static Axis[] Axes(string layout)=>Data.Controls.GetValueOrDefault(layout)??[];
    internal static string Layout(int race,int gender,int clan)
    {
        if(race is <1 or >8 or 3)return "";
        if(gender==1)return "female";
        if(gender!=0||race is 5 or 7)return "";
        return race==1&&clan==2?"highlander":"standard";
    }
    internal static string Prefix(string layout)=>layout=="female"?"shape:f:":"shape:m:";
    internal static bool Enabled(Dictionary<string,string> state)=>state.GetValueOrDefault("shape:mode")=="Aetherform testing";
    internal static string Pick(Dictionary<string,string> state,string layout,Axis axis)
    {
        string value=state.GetValueOrDefault(Prefix(layout)+axis.Key,axis.Default);
        return axis.Choices.Contains(value)?value:axis.Default;
    }
    private readonly SemaphoreSlim gate=new(1);
    private readonly Dictionary<string,Task<Dictionary<string,string>>> jobs=[];
    internal volatile string Status="";
    private long retry;
    internal Dictionary<string,string>? Resolve(string config,string layout,Dictionary<string,string> state,string python,Func<byte[]> template,CancellationToken token)
    {
        if(string.IsNullOrEmpty(python)){Status="Preparing the refit runtime…";return null;}
        string json=JsonSerializer.Serialize(Axes(layout).ToDictionary(x=>x.Key,x=>Pick(state,layout,x)));
        string key=Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(layout+json+Data.Packs["core.zip"])));
        if(jobs.TryGetValue(key,out var job))
        {
            if(job.IsCompletedSuccessfully)return job.Result;
            if(!job.IsFaulted)return null;
            Status=job.Exception!.GetBaseException().Message;
            if(retry==0)retry=Environment.TickCount64+60000;
            if(Environment.TickCount64<retry)return null;
            retry=0;
        }
        var raw=template();
        jobs[key]=Task.Run(()=>Build(Path.Combine(config,"shapes-103"),layout,key,python,raw,json,token),token);
        return null;
    }
    private async Task Install(string root,string name,CancellationToken token)
    {
        string sha=Data.Packs[name],marker=Path.Combine(root,name+".ready");
        if(File.Exists(marker)&&File.ReadAllText(marker)==sha)return;
        Status="Downloading "+name+"…";
        using var http=new HttpClient{Timeout=TimeSpan.FromMinutes(60)};
        string archive=Path.Combine(root,name+"."+Guid.NewGuid().ToString("N")+".partial");
        try
        {
            using var input=await http.GetStreamAsync("https://github.com/kaldigo/FFXIVAetherform/releases/download/testing-shapes-v0.4.0.103/"+name,token);
            using var cancel=token.Register(input.Dispose);
            Aether.IO.AtomicFile.Write(archive,stream=>
            {
                var buffer=new byte[131072];long size=0;int read;
                while((read=input.Read(buffer,0,buffer.Length))>0)
                {
                    token.ThrowIfCancellationRequested();
                    if((size+=read)>750000000)throw new InvalidDataException("Shape archive too large");
                    stream.Write(buffer,0,read);
                }
            });
            using(var stream=File.OpenRead(archive))
                if(Convert.ToHexStringLower(await SHA256.HashDataAsync(stream,token))!=sha)throw new InvalidDataException("Checksum failed for "+name);
            Status="Installing "+name+"…";
            ZipFile.ExtractToDirectory(archive,root,true);
            Aether.IO.AtomicFile.WriteAllText(marker,sha);
        }
        finally{Aether.IO.AtomicFile.Delete(archive);}
    }
    private async Task<Dictionary<string,string>> Build(string root,string layout,string key,string python,byte[] template,string json,CancellationToken token)
    {
        await gate.WaitAsync(token);
        string temp=Path.Combine(root,Guid.NewGuid().ToString("N"));
        try
        {
            Directory.CreateDirectory(root);
            foreach(string name in Data.Packs.Keys.Where(n=>n=="core.zip"||n.StartsWith(layout=="female"?"female":"male",StringComparison.Ordinal)))
                await Install(root,name,token);
            string output=Path.Combine(root,key);
            if(!Directory.Exists(output))
            {
                Status="Generating "+layout+"…";
                Directory.CreateDirectory(temp);
                string path=Path.Combine(temp,"options.json"),result=Path.Combine(temp,"result");
                Aether.IO.AtomicFile.WriteAllText(path,json);
                var info=new ProcessStartInfo(python){UseShellExecute=false,CreateNoWindow=true,RedirectStandardError=true,WorkingDirectory=root,
                    ArgumentList={"-I","-B",Path.Combine(root,"generate.py"),layout,path,result}};
                info.Environment["OPENBLAS_NUM_THREADS"]="1";
                using var process=Process.Start(info)??throw new IOException("Could not start the shape resolver");
                using var cancel=token.Register(()=>{try{process.Kill(true);}catch(InvalidOperationException){}});
                string error=await process.StandardError.ReadToEndAsync(token);
                await process.WaitForExitAsync(token);
                if(process.ExitCode!=0)throw new InvalidDataException("Shape generation failed. "+error.Trim().Split('\n').Last());
                foreach(string slot in new[]{"_top","_dwn"})
                    Aether.IO.AtomicFile.WriteAllBytes(Path.Combine(result,slot+".mdl"),ShapeModel.Build(template,Path.Combine(result,slot)));
                Directory.Move(result,output);
            }
            var files=JsonSerializer.Deserialize<Dictionary<string,string>>(File.ReadAllBytes(Path.Combine(output,"files.json")))!
                .ToDictionary(p=>p.Key,p=>Path.Combine(root,"surfaces",p.Value),StringComparer.OrdinalIgnoreCase);
            string code=layout=="female"?"0201":layout=="highlander"?"0301":"0101";
            foreach(string set in new[]{"0000","0279"})
                foreach(string slot in new[]{"_top","_dwn"})
                    files[$"chara/equipment/e{set}/model/c{code}e{set}{slot}.mdl"]=Path.Combine(output,slot+".mdl");
            if(files.Values.Any(x=>!File.Exists(x)))throw new IOException("Incomplete shape installation");
            Status="Shape ready.";
            return files;
        }
        finally
        {
            gate.Release();
            if(Directory.Exists(temp))Directory.Delete(temp,true);
        }
    }
}
