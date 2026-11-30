"""Run all shared garment stages from an outfit data configuration."""
import argparse,json
from pathlib import Path
import numpy as np
from prepare_garment import prepare
from garment_analysis import analyze,save_analysis,digest
from garment_binding import bind
from garment_pipeline import reconstruct,refit,postprocess,read_analysis
from review_garment import review
from garment_deformation import run as deform


def run(config_path):
    config_path=Path(config_path);c=json.loads(config_path.read_text());root=Path(c['output'])
    if root.exists():raise ValueError('Output already exists; choose a new run folder')
    root.mkdir(parents=True)
    manifest=dict(schema=1,status='running',config=c,configSha256=digest(config_path),completedStages=[])
    def stage(name):
        manifest['completedStages'].append(name);(root/'run.json').write_text(json.dumps(manifest,indent=2)+'\n');print('Completed',name,flush=True)
    (root/'run.json').write_text(json.dumps(manifest,indent=2)+'\n')
    prepare(c['snapshot'],c['assets'],c['densityReference'],root/'prepared',c.get('densityFactor',4.),c.get('densityGroups'),c.get('densityControl'));stage('prepare')
    source=root/'prepared/source-reference.npz';control=root/'prepared/control.npz';analysis_path=root/'analysis.json'
    if c.get('constructionSource'):
        from garment_automatic_construction import build_policy
        policy,_=build_policy(source,control,c['constructionSource'],root/'automatic-construction');c['constructionAnalysis']=str(policy)
    support_fixed=[];native_attachments=list(c.get('nativeAttachmentVertices',()));support_report=None
    if c.get('constructionAnalysis'):
        from garment_construction_controls import construction_controls
        support_fixed,support_native,support_report=construction_controls(source,control,c['constructionAnalysis'],root/'construction-analysis');native_attachments+=list(support_native)
    rigid_faces=json.loads(Path(c['constructionAnalysis']).read_text()).get('rigidNativeFaces',[]) if c.get('constructionSource') else []
    a=analyze(np.load(source),np.load(control),json.loads((Path(c['assets'])/'materials.json').read_text()),c.get('materialRoles'),c.get('profileRadiusMm'),c.get('sharpAngleDegrees',40.),extra_protected_vertices=support_fixed,native_attachment_vertices=native_attachments,native_rigid_faces=rigid_faces)
    if support_report:a['constructionControls']=support_report
    if 'reconstructionBoundaryCurves' in c:
        a['reconstructionBoundaryCurves']=c['reconstructionBoundaryCurves']
        a.pop('freeRimAnalysis',None) # Explicit policies must fail rather than defer.
    save_analysis(analysis_path,a,source,control);stage('analyze')
    reconstruct(source,control,analysis_path,c['snapshot'],c['assets'],root/'reconstruction',c.get('skinBendingWeightMm2',64.),c.get('layerSeparation'),c.get('reconstructionNormalInput','neutral'));stage('reconstruct')
    reference=root/'reconstruction/normal-map-reference.npz';b,report=bind(np.load(reference),read_analysis(analysis_path),np.load(c['bodyAtlas']),c.get('skinUvConvention','identity'),c.get('bodyRegion'),c.get('bodyField'))
    folder=root/'bindings';folder.mkdir();np.savez_compressed(folder/'bindings.npz',**b);report['inputHashes']={str(x):digest(x) for x in [reference,analysis_path,c['bodyAtlas']]};(folder/'report.json').write_text(json.dumps(report,indent=2)+'\n');stage('bind')
    refit(reference,folder/'bindings.npz',analysis_path,root/'refit',folder/'bindings.npz');stage('refit')
    postprocess(root/'refit/mesh.npz',reference,root/'refit/attachments.npz',analysis_path,root/'postprocess',c.get('postprocessRadiusMm',12.),c.get('postprocessFidelityMm',5.),c.get('postprocessMaximumMovementMm',2.));stage('postprocess')
    final_mesh=root/'postprocess/mesh.npz'
    if c.get('constructionAnalysis'):
        _,construction_report=deform(reference,final_mesh,root/'refit/attachments.npz',analysis_path,c['constructionAnalysis'],root/'deformation');stage('deformation')
        final_mesh=root/'deformation/mesh.npz'
        if construction_report['unresolvedSupportFaces']:
            a['warnings'].append('Construction analysis has unreviewed supported regions; inspect deformation/report.json')
    else:
        a['warnings'].append('No constructionAnalysis supplied: support-driven routing was not performed')
    if c.get('comparisonReference'):
        review(final_mesh,c['comparisonReference'],analysis_path,root/'review');stage('review')
    manifest['finalMesh']=str(final_mesh);manifest['status']='review_candidate';manifest['warnings']=a['warnings'];manifest['artifacts']={str(p.relative_to(root)).replace('\\','/'):digest(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name!='run.json'}
    (root/'run.json').write_text(json.dumps(manifest,indent=2)+'\n');return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);a=p.parse_args();run(a.config)
