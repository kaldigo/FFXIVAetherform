"""Build the runtime integration without editing the user's active plugin checkout."""
import argparse,difflib,hashlib,json,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
from prepare_standard_mod_sources import equip as standardize_equip

ROOT=Path(__file__).resolve().parent

def replace_once(text,old,new):
    if text.count(old)!=1:raise ValueError('Plugin integration source changed: '+old[:100])
    return text.replace(old,new,1)

def build(output):
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    source=ROOT.parent/'FFXIVAetherform/src';original=(source/'EquipRefits.cs').read_text();text=original
    paths=[p for p in source.rglob('*.cs') if not {'bin','obj'}.intersection(p.relative_to(source).parts)]
    paths+=list((source.parent/'solver').glob('*.cs'))+[source/'Aetherform.csproj']
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    for old,new in [
        ('private readonly ClassificationStore classifications;','private readonly ClassificationStore classifications;\n    private readonly RuntimeRefitService runtime;'),
        ('classifications = new(config, message => log.Warning("{Message}",message));','classifications = new(config, message => log.Warning("{Message}",message));\n        runtime = new(config,message=>log.Warning("{Message}",message));'),
        ('FamilyRefit.Input? Family = null,string CustomRevision="")','FamilyRefit.Input? Family = null,string CustomRevision="",RuntimeRefitService.Entry? Runtime=null)'),
        ('internal string Revision => Family?.Revision ?? (CustomRevision.Length==0?Classification.Revision:Hash(Classification.Revision+CustomRevision));','internal string Revision => Family?.Revision ?? Hash(Classification.Revision+CustomRevision+Runtime?.Revision);'),
        ('return custom.Length==0?revision:Hash(revision+custom);','return Hash(revision+custom+runtime.Get(path).Revision);'),
        ('classifications.Poll();','classifications.Poll();runtime.Poll();'),
        ('CustomRevision:customCurrent.Revision([path]));','CustomRevision:customCurrent.Revision([path]),Runtime:runtime.Get(path));'),
        ('+classifications.Generation;','+classifications.Generation+"|"+runtime.Generation;'),
        ('classification)=>GarmentFit.Generate(prepared,item.Slot,item.Race,originals,selected,request.LegOptions,','classification)=>runtime.Generate(item.Runtime,item.Path,prepared,item.Slot,item.Race,originals,selected,request.LegOptions,'),
        ('classification,log,request.ChestOption,request.LegOption);','classification,log,request.ChestOption,request.LegOption,token);'),
    ]:text=replace_once(text,old,new)
    text=standardize_equip(text)
    text=replace_once(text,'customFits.Dispose();','customFits.Dispose();runtime.Dispose();')
    (out/'EquipRefits.cs').write_text(text)
    (out/'integration.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile='src/EquipRefits.cs',tofile='src/EquipRefits.cs')))
    tree=ET.parse(source/'Aetherform.csproj');project=tree.getroot()
    props=project.find('PropertyGroup');ET.SubElement(props,'EnableDefaultCompileItems').text='false'
    for child in list(project):
        if child.tag=='PropertyGroup' and child.find('AetherglassSource') is not None:project.remove(child)
    for group in project.findall('ItemGroup'):
        for item in list(group):
            path=item.get('Include')
            if item.tag=='ProjectReference' and path=='../solver/Headless.csproj':item.set('Include',str(ROOT/'tools/runtime-legacy/Legacy.csproj'))
            elif item.tag=='ProjectReference' and 'AetherglassSource' in (path or ''):item.set('Include',str(ROOT.parent/'AetherglassUI/Library/AetherglassUI.csproj'))
            elif path and path.startswith('../'):item.set('Include',str((source/path).resolve()))
            elif item.tag=='None' and item.get('Update')=='Aetherform.json':
                item.attrib.pop('Update');item.set('Include',str(source/'Aetherform.json'))
    group=ET.SubElement(project,'ItemGroup')
    ET.SubElement(group,'Compile',Include=str(source/'**/*.cs'),Exclude=str(source/'obj/**/*.cs')+';'+str(source/'bin/**/*.cs')+';'+str(source/'EquipRefits.cs'))
    ET.SubElement(group,'Compile',Include=str(out/'EquipRefits.cs'))
    ET.SubElement(group,'Compile',Include=str(ROOT/'tools/runtime-plugin/RuntimeRefitService.cs'))
    ET.SubElement(group,'Compile',Include=str(ROOT/'tools/runtime-plugin/RuntimeBackendBootstrap.cs'))
    path=out/'RuntimePlugin.csproj';tree.write(path,encoding='unicode')
    subprocess.run(['dotnet','build',str(path),'-m:1','--disable-build-servers','-v:q'],check=True,cwd=ROOT)
    entries=[]
    bundles=ROOT/'outputs/refit-routing-v1/ten-inputs'
    for bundle in sorted(bundles.glob('c*.json')):
        record=json.loads(bundle.read_text());model=record['model']
        pipeline=ROOT/'outputs/uniform-one-density-ten-v2/1x/new'/model/'config.json'
        entries.append(dict(model=model,sourceSha256=record['sourceSha256'],analysis=str(bundle),pipeline=str(pipeline)))
    index=out/'analysis-index.json';index.write_text(json.dumps(dict(schema=1,entries=entries),indent=2)+'\n')
    settings=dict(schema=1,backendRoot=str(ROOT),python='C:/Python310/python.exe',pythonPaths=[str(ROOT.parent/'.work/garment-source/density-python'),str(ROOT.parent/'.work/body-map-deps')],index=str(index))
    (out/'bin/Debug/net10.0-windows/runtime-refit.json').write_text(json.dumps(settings,indent=2)+'\n')
    for path,sha in hashes.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=sha:raise ValueError('Plugin source changed during isolated build: '+path)
    (out/'build-inputs.json').write_text(json.dumps(dict(sourceInputsUnchanged=True,inputHashes=hashes,registrationEntries=len(entries),installed=False),indent=2)+'\n')
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True)
    print(build(parser.parse_args().output))
