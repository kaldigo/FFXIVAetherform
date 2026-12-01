"""Verify and summarize a completed isolated zone refit review directory."""
import argparse,hashlib,json,subprocess
from pathlib import Path
from collections import Counter
from PIL import Image,ImageDraw,ImageFont


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(folder):
    folder=Path(folder);records=[];code_sets=[];cards=[];source_hashes={};font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',18)
    for prepared in sorted(folder.glob('*/prepared-source/prepare-report.json')):
        case=prepared.parent.parent.name;prep=json.loads(prepared.read_text());snapshot=json.loads(Path(prep['sourcePath']).read_text())
        native=Path(snapshot['sourcePath']);assert digest(native)==snapshot['sha256']==prep['sourceHash'];source_hashes[str(native)]=snapshot['sha256']
        for size in ['small','medium','large']:
            result_folder=prepared.parent.parent/'trial-1'/size;result=json.loads((result_folder/'result.json').read_text())
            if size=='medium':assert (result_folder/'comparison.png').exists()
            code_sets.append(result['solverCodeHashes']);pose=result_folder/'pose-probes.json'
            row=dict(case=case,size=size,status=result['status'],reasons=result.get('declineReasons',[]),seconds=result['seconds'],audit=result.get('audit'),layers=result.get('layers'),supports=result.get('solve'),movement=result.get('movementFromBodyFieldMm'),crossings=result.get('crossings'),uvConflicts=len(result['bodyBinding']['uvConflictVertices']))
            if pose.exists():row['poseProbe']=json.loads(pose.read_text())
            records.append(row)
            if size=='medium':cards.append((case,result_folder))
    if not records:raise ValueError('No completed trials')
    assert all(s==code_sets[0] for s in code_sets),'Trials used different solver code'
    expected=3*len(list(folder.glob('*/input/snapshot.json')))
    assert len(records)==expected,'Incomplete size coverage'
    status=Counter(r['status'] for r in records);reasons=Counter(reason for r in records for reason in r['reasons'])
    report=dict(sourceCommit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).resolve().parents[1],text=True).strip(),trials=len(records),garments=len(cards),sizes=['small','medium','large'],statusCounts=dict(status),reasonCounts=dict(reasons),sameSolverCodeVerified=True,solverCodeHashes=code_sets[0],sourceHashesVerifiedUnchanged=source_hashes,installedFilesWritten=False,pluginPublished=False,runtimeRoute='existing-handler',productionReady=False,scope='Static experimental zone candidates, plus diagnostic authored-weight poses; no converted movement or physics.',cases=records)
    (folder/'review.json').write_text(json.dumps(report,indent=2)+'\n')
    cols=4;tile_w=480;tile_h=500;rows=(len(cards)+cols-1)//cols
    canvas=Image.new('RGB',(cols*tile_w,rows*tile_h+65),'#18202a');draw=ImageDraw.Draw(canvas)
    links=[]
    for i,(case,p) in enumerate(cards):
        x=(i%cols)*tile_w;y=(i//cols)*tile_h
        canvas.paste(Image.open(p/'comparison.png').crop((960,36,1440,476)),(x,y+35));draw.text((x+12,y+5),case+' / medium zone candidate',font=font,fill='white')
        draw.text((x+12,y+474),'Experimental / see acceptance report',font=font,fill='#ffbb8a')
        links.append(f'<section><h2>{case}</h2><a href="{case}/trial-1/medium/result.json">Acceptance</a> | <a href="{case}/trial-1/medium/pose-probes.json">Pose probes</a><img src="{case}/trial-1/medium/comparison.png"></section>')
    draw.text((12,rows*tile_h+8),'Real geometry candidates. Texture normal maps OFF. Declined trials are retained for diagnosis, not approved fits.',font=font,fill='white')
    draw.text((12,rows*tile_h+35),'All source inputs hash-verified. Three AF sizes per garment. Existing handler remains the runtime route.',font=font,fill='white');canvas.save(folder/'medium-front-overview.png')
    (folder/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Zone constraint refit trials</title><style>body{background:#18202a;color:#eee;font:18px system-ui;margin:24px}img{max-width:100%;display:block}a{color:#8bd7ff}</style><h1>Experimental zone refits</h1><p>Geometry comparisons, not production fits. Original files unchanged. <a href="review.json">Complete review and gates</a></p>'+''.join(links),encoding='utf-8')
    print(json.dumps(dict(trials=len(records),garments=len(cards),statusCounts=dict(status),reasonCounts=dict(reasons)),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder');summarize(p.parse_args().folder)
