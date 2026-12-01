"""Analysis-aware solver selection shared by runtime and authoring jobs."""
from dataclasses import asdict,dataclass
import hashlib,json
from pathlib import Path


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Analysis:
    usable:bool
    reason:str
    revision:str=''
    construction:dict|None=None


@dataclass(frozen=True)
class Route:
    mode:str
    requestedSolver:str
    executableSolver:str
    density:int|None
    analysisReason:str
    analysisRevision:str
    readinessReason:str

    def record(self):return asdict(self)


def inspect_analysis(path,model,source_hash):
    if path is None:return Analysis(False,'missing-analysis')
    try:
        path=Path(path);data=json.loads(path.read_text())
        if data.get('schema')!=1 or data.get('kind') not in ('af-construction-bundle-v1','af-zone-source-bundle-v1'):return Analysis(False,'unsupported-analysis-schema')
        if data.get('model')!=model:return Analysis(False,'analysis-model-mismatch')
        if data.get('sourceSha256','').lower()!=source_hash.lower():return Analysis(False,'analysis-source-mismatch')
        if data.get('sourceCompilationReady') is not True:return Analysis(False,'incomplete-analysis')
        for entry in data['files'].values():
            p=Path(entry['path']);p=p if p.is_absolute() else path.parent/p
            if digest(p)!=entry['sha256']:return Analysis(False,'analysis-payload-changed')
        if data['kind']=='af-zone-source-bundle-v1':
            if not {'snapshot','materials','bodyReference'}.issubset(data['files']):return Analysis(False,'incomplete-analysis-payload')
            def resource(key):
                p=Path(data['files'][key]['path']);return p if p.is_absolute() else path.parent/p
            snapshot=json.loads(resource('snapshot').read_text())
            if snapshot['sha256'].lower()!=source_hash.lower():return Analysis(False,'analysis-source-mismatch')
            return Analysis(True,'usable-source-zone-analysis',digest(path),{})
        required={'working','facts','relationships','compiledSummary','denseSource','parts'}
        if not required.issubset(data['files']):return Analysis(False,'incomplete-analysis-payload')
        spec=data['constructionSource'];compiled=Path(spec['compiled'])
        # Bind the actual consumed filenames, not just an unrelated valid list.
        expected={'working':compiled/'working.npz','facts':compiled/'facts.npz','relationships':compiled/'source-relationships.json','compiledSummary':compiled/'summary.json','denseSource':Path(spec['denseSource']),'parts':Path(spec['parts'])}
        for key,p in expected.items():
            entry=Path(data['files'][key]['path']);entry=entry if entry.is_absolute() else path.parent/entry
            if entry.resolve()!=p.resolve():return Analysis(False,'analysis-payload-address-mismatch')
        return Analysis(True,'usable-analysis',digest(path),spec)
    except (OSError,ValueError,KeyError,TypeError,AttributeError):return Analysis(False,'invalid-analysis')


def select_route(mode,analysis,density=None,native_export=False,movement=False):
    if mode not in ('runtime','custom'):raise ValueError('Mode must be runtime or custom')
    if density is not None and (type(density) is not int or density not in (1,2,4)):raise ValueError('Density must be 1, 2 or 4')
    if mode=='runtime' and density not in (None,1):raise ValueError('Runtime density is fixed at 1x; 2x/4x require custom mode')
    if not analysis.usable:
        if mode=='custom' and density in (2,4):raise ValueError('High-resolution authoring requires usable garment analysis')
        return Route(mode,'legacy','legacy',None,analysis.reason,analysis.revision,'')
    factor=1 if density is None else density
    reason=''
    if mode=='runtime':
        missing=[]
        if not native_export:missing.append('native-export')
        if not movement:missing.append('movement-validation')
        reason='new-runtime-unavailable:'+','.join(missing) if missing else ''
    return Route(mode,'analyzed','legacy' if reason else 'analyzed',factor,analysis.reason,analysis.revision,reason)


def publish_analysis(spec,model,source_hash,output):
    """Seal source-analysis inputs/outputs; does not run or approve a classifier."""
    import numpy as np
    compiled=Path(spec['compiled']).resolve();parts=Path(spec['parts']).resolve();summary=json.loads((compiled/'summary.json').read_text())
    if summary['model']!=model or summary['sourceHash'].lower()!=source_hash.lower():raise ValueError('Source analysis belongs to another model')
    program=summary['program']
    if program.get('sourceCompilationReady') is not True or program.get('placementReview',0):raise ValueError('Source construction requires review')
    inputs={Path(p).resolve():sha for p,sha in summary['inputHashes'].items()}
    for p,sha in inputs.items():
        if digest(p)!=sha:raise ValueError('Changed source-analysis input: '+str(p))
    dense=[p for p in inputs if p.name.endswith('-dense-input.npz')]
    if len(dense)!=1:raise ValueError('Analysis must identify its density source')
    with np.load(dense[0]) as d,np.load(compiled/'working.npz') as w:
        rows=len(d['t']);cells=w['factWorkingCell'];bary=w['factWorkingBary'];ops=w['operations']
        if len(cells)!=rows or len(ops)!=rows or bary.shape!=(rows,3,3):raise ValueError('Incomplete analysis lineage')
        if np.any(ops==0) or np.any(ops.astype(np.int64)&~127) or not np.isfinite(bary).all():raise ValueError('Invalid source operations')
        roles=json.loads(parts.read_text());ids={int(p['id']) for p in roles['parts']}
        cloth_regions=np.unique(d['ids'][(ops&32)==0])
        if not set(map(int,cloth_regions)).issubset(ids):raise ValueError('Part analysis does not cover cloth regions')
    paths=dict(working=compiled/'working.npz',facts=compiled/'facts.npz',relationships=compiled/'source-relationships.json',compiledSummary=compiled/'summary.json',denseSource=dense[0],parts=parts)
    paths.update({'input-'+str(i):p for i,p in enumerate(inputs)})
    data=dict(schema=1,kind='af-construction-bundle-v1',model=model,sourceSha256=source_hash.lower(),sourceCompilationReady=True,
              constructionSource=dict(compiled=str(compiled),denseSource=str(dense[0]),parts=str(parts)),
              files={key:dict(path=str(p),sha256=digest(p)) for key,p in paths.items()})
    out=Path(output)
    if out.exists():raise FileExistsError('Analysis bundles are immutable')
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(data,indent=2)+'\n');return data
