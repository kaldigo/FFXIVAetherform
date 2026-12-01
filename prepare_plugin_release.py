"""Promote the tested runtime/layout implementation into an isolated AF checkout."""
import argparse,json,shutil,subprocess
from pathlib import Path
from prepare_standard_mod_sources import standalone

ROOT=Path(__file__).resolve().parent
def once(text,old,new):
    if text.count(old)!=1:raise ValueError('Release integration source changed: '+old[:100])
    return text.replace(old,new,1)

def prepare(destination,build,runtime):
    dest=Path(destination).resolve();build=Path(build).resolve();runtime=Path(runtime).resolve();active=ROOT.parent/'FFXIVAetherform'
    # Integrate the tested delta against the latest release source, retaining
    # fixes already published after the active development checkout's base.
    latest=dest/'src/EquipRefits.cs';base=active/'src/EquipRefits.cs'
    temporary=dest/'artifacts/source-merge';temporary.mkdir(parents=True,exist_ok=True)
    paths=[temporary/name for name in ['ours.cs','base.cs','published.cs']]
    for target,original in zip(paths,[build/'EquipRefits.cs',base,latest]):target.write_bytes(original.read_text().encode('utf-8'))
    merge=subprocess.run(['git','merge-file','-p',*map(str,paths)],capture_output=True)
    if merge.returncode:raise ValueError('Published source and runtime overlay require a reviewed merge; source inputs were preserved')
    latest.write_text(merge.stdout.decode('utf-8').replace('\r\n','\n'))
    for name in ['RuntimeRefitService.cs','RuntimeBackendBootstrap.cs']:shutil.copy2(ROOT/'tools/runtime-plugin'/name,dest/'src'/name)
    for name in ['AnalyzedWriter.cs','RefitModLayout.cs','RefitModEditable.cs','StandardStandalonePublisher.cs']:shutil.copy2(ROOT/'tools/runtime-legacy'/name,dest/'solver'/name)
    standalone(dest/'solver/StandaloneRefit.cs',dest/'solver/StandaloneRefit.cs')
    for p in (ROOT/'resources/runtime-correspondence').rglob('*.gz'):
        q=dest/'solver'/p.relative_to(ROOT/'resources/runtime-correspondence');q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
    # Keep the established geometry regressions; point standalone checks at the
    # actual new publisher instead of historical clone-all-options assertions.
    text=(ROOT/'tools/mod-layout-check/Program.cs').read_text();text=text[text.index('static class Checks'):].replace('static class Checks','internal static class StandardModLayoutCheck',1)
    (dest/'tests/StandardModLayoutCheck.cs').write_text('using System.Text.Json;\nusing System.Text.Json.Nodes;\nusing System.Security.Cryptography;\nusing Aetherform.Geometry;\n'+text)
    (dest/'tests/StandaloneRefitCheck.cs').write_text('''using Aetherform.Geometry;
internal static class StandaloneRefitCheck
{
    internal static void Run()
    {
        bool source=true,output=false;
        StandaloneRefit.Activate(()=>{},v=>output=v,false,[(Action<bool>)(v=>source=v)]);
        if(source||!output)throw new Exception("Standalone activation order failed");
        source=true;output=false;
        try{StandaloneRefit.Activate(()=>throw new IOException("test"),v=>output=v,false,[(Action<bool>)(v=>source=v)]);}catch(IOException){}
        if(!source||output)throw new Exception("Standalone activation rollback failed");
        StandardModLayoutCheck.Run([Path.Combine(Path.GetTempPath(),"af-standard-mod-"+Guid.NewGuid().ToString("N"))]);
    }
}
''')
    project=dest/'tests/GeometryCheck.csproj';text=project.read_text();text=once(text,'<Compile Include="../solver/StandaloneRefit.cs" Link="StandaloneRefit.cs" />','<ProjectReference Include="../solver/Headless.csproj" />');project.write_text(text)
    test=dest/'tests/CustomFitCheck.cs';text=test.read_text()
    text=once(text,'},augment:node=>optionsType.GetMethod("Append")!.Invoke(exportOptions,[node,sourceMod,library]));','},augment:node=>optionsType.GetMethod("Append")!.Invoke(exportOptions,[node,sourceMod,library]),size:"Medium | Medium");')
    start=text.index('            if(!JsonNode.DeepEquals(export["PageNames"]');end=text.index('            // Combining containers',start)
    text=text[:start]+'''            var customGroup=export["Groups"]!.AsArray().OfType<JsonObject>().Single(g=>g["Name"]!.GetValue<string>().StartsWith("Custom fits"));
            if(export["PageNames"]!["0"]!.GetValue<string>()!="Sizes"||export["PageNames"]!["1"]!.GetValue<string>()!="Options"||
                !customGroup["Options"]![1]!["Name"]!.GetValue<string>().StartsWith("[AL] ")||
                !File.ReadAllBytes(Path.Combine(output,customGroup["Options"]![1]!["Files"]![game]!.GetValue<string>())).SequenceEqual(replacement))
                throw new Exception("Standalone custom model or standard tabs were lost");
'''+text[end:];test.write_text(text)
    shutil.copy2(runtime/'runtime-refit.json',dest/'src/runtime-refit.json')
    project=dest/'src/Aetherform.csproj';text=project.read_text();text=once(text,'<None Update="Aetherform.json" CopyToOutputDirectory="PreserveNewest" />','<None Update="Aetherform.json" CopyToOutputDirectory="PreserveNewest" />\n    <None Update="runtime-refit.json" CopyToOutputDirectory="PreserveNewest" />');project.write_text(text)
    descriptor=json.loads((runtime/'runtime-refit.json').read_text());(dest/'assets/refit-runtime-release.json').write_text(json.dumps(descriptor,indent=2)+'\n')
    shutil.copy2(ROOT/'penumbra-mod-format.md',dest/'docs/penumbra-mod-format.md')
    shutil.copy2(ROOT/'penumbra-mod-format.json',dest/'docs/penumbra-mod-format-validation.json')
    print(dest)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--destination',required=True);p.add_argument('--build',required=True);p.add_argument('--runtime',required=True);a=p.parse_args();prepare(a.destination,a.build,a.runtime)
