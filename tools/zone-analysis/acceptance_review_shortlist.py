"""Compact visual index of the saved acceptance review; no mesh operations."""
from review_acceptance_regions import *

groups=[('skin-and-edge-review.png',[
    ('lunar-envoy',1,1,'Lunar Envoy / rear waistband: small exposed skin patch'),
    ('holy-rainbow',6,0,'Holy Rainbow / flower and clothing edge'),
    ('etoile',1,1,'Etoile / rear shoulder and sleeve contacts'),
    ('cotton-smalls',1,2,'Cotton Smalls / side lacing and trim contacts')]),
    ('layer-contact-review.png',[
    ('credendum',6,2,'Credendum / overlapping decorative edge'),
    ('ruffled-dress',1,1,'Ruffled Dress / rear collar contacts'),
    ('mistwake',1,0,'Mistwake / layered ankle ornament'),
    ('scorpion',1,0,'Scorpion / skin and armour join')])]

def main():
    for name,items in groups:
        out=Image.new('RGB',(1170,1647),'#18202a');draw=ImageDraw.Draw(out)
        for k,(case,num,row,title) in enumerate(items):
            im=Image.open(OUT/case/f'region-{num:02d}.png');y=k*393
            draw.text((10,y+5),title,font=FONT,fill='white')
            for col,src in enumerate([0,2,3]):
                draw.text((col*390+10,y+31),['Vanilla reconstruction','Current AF / clean','Current AF / flagged faces'][col],font=FONT,fill='white')
                out.paste(im.crop((src*390,row*340+35,(src+1)*390,row*340+340)),(col*390,y+53))
        draw.text((10,1580),'Red: crossing faces. Orange: clearance witnesses. Cyan: UV conflict faces.',font=FONT,fill='white')
        draw.text((10,1605),'Flag size is triangle size, not penetration depth. Geometry shading; texture normals OFF.',font=FONT,fill='white')
        out.save(OUT/name)
    page=(OUT/'index.html').read_text(encoding='utf-8');rows=json.loads((OUT/'review.json').read_text())
    for r in rows:
        c=r['case'];probe=r['transportedSourceOrientationProbe']
        note=f'<p>Source-orientation estimate: {probe["initialOpposedCurrentAligned"]} initial-opposed/current-aligned; {probe["currentOpposed"]} still opposed. This is a local orientation probe, not a topology guarantee. <a href="{c}/contact-sheet.png">All region thumbnails</a></p>'
        if f'href="{c}/contact-sheet.png"' not in page:
            page=page.replace('<h2>'+c+'</h2>','<h2>'+c+'</h2>'+note)
    (OUT/'index.html').write_text(page,encoding='utf-8')
    print('11 case review complete; regions',sum(len(r['regions']) for r in rows))
    print('orientation estimated corrected',sum(r['transportedSourceOrientationProbe']['initialOpposedCurrentAligned'] for r in rows),'of',sum(len(r['orientationWarningFaces']) for r in rows))

if __name__=='__main__':main()
