"""Content regressions for the supplied JxT designs and original colour choices."""
import hashlib,json,re,struct,unittest,zipfile,zlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

class OverlayCatalogueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with zipfile.ZipFile(ROOT/'assets/appearance.zip') as pack:cls.catalogue=json.loads(pack.read('appearance.json'))
        cls.designs={d['Id']:d for d in cls.catalogue['Overlays']}
    def test_every_supplied_design_and_authored_layout_is_present(self):
        expected={'clan-marks','jxt-dainty-blossom','jxt-yucca','jxt-long','jxt-hocus-asym','jxt-hocus-sym','jxt-rosebud','jxt-xbound','jxt-xbound-no-arm-line','jxt-tarot','jxt-wolfy','jxt-wolfy-no-collarbone','jxt-candy-kitsune','jxt-magnolia','jxt-sun-tribe-hrothgals','jxt-starchild','jxt-starchild-tbse','jxt-old-world','jxt-astro','jxt-sun-tribe'}
        self.assertEqual(set(self.designs),expected)
        self.assertEqual(len(self.catalogue['OverlaySources']),15)
    def test_original_colour_labels_are_retained(self):
        self.assertEqual(set(self.designs['jxt-yucca']['Colors']),{'White','Black','Sun A','Moon A','Sun B','Moon B'})
        self.assertEqual(set(self.designs['jxt-sun-tribe-hrothgals']['Colors']),{'Tan','Warm','Natural','Midnight','Moonlight'})
        self.assertEqual(set(self.designs['jxt-magnolia']['Colors']),{'Black','White'})
    def test_bibo_source_audit_matches_this_catalogue(self):
        report=json.loads((ROOT/'docs/overlay-source-validation.json').read_text(encoding='utf8'))
        self.assertEqual(report['Scope'],'AF Bibo body overlays')
        self.assertEqual(report['CatalogueSha256'],hashlib.sha256((ROOT/'assets/appearance.zip').read_bytes()).hexdigest())
        self.assertFalse(report['Failures'])
        expected={id for id,d in self.designs.items() if any(route.startswith('chara/bibo') for route in d.get('DiffuseMasks',{}))}
        self.assertEqual({row['Id'] for row in report['Checks']},expected)
        self.assertTrue(all(row['Route'].startswith('chara/bibo') for row in report['Checks']))
        self.assertEqual({x['File']:x['SHA256'] for x in report['Sources']},{x['File']:x['SHA256'] for x in self.catalogue['OverlaySources']})

    def test_kitty_native_face_colours_and_unmarked_skin_are_preserved(self):
        report=json.loads((ROOT/'docs/kitty-native-colour-validation.json').read_text(encoding='utf8'))
        self.assertEqual({row['Face'] for row in report['Checks']},{2,3,4,101,102,103,104})
        clan=self.designs['clan-marks']
        with zipfile.ZipFile(ROOT/'assets/appearance.zip') as pack:
            def field(name):
                raw=pack.read(name)
                if raw[3:4]==b'2':raw=raw[:8]+zlib.decompress(raw[8:])
                return raw[8:]
            for row in report['Checks']:
                material=row['Material'];preset=row['Preset']
                self.assertEqual(clan['PaletteImages'][preset][material],row['Palette'])
                self.assertEqual(clan['PresetMasks'][material][preset],row['Mask'])
                self.assertEqual(self.catalogue['CleanDiffuse'][material],row['Clean'])
                clean=pack.read(row['Clean']);self.assertEqual(struct.unpack_from('<I',clean,4)[0],5200)
                art=field(row['Palette']);mask=field(row['Mask'])
                for index,r,g,b in row['Samples']:
                    coverage=mask[index]/255;opacity=art[index*4+3]/255
                    for c,expected in enumerate([r,g,b]):
                        ink=(art[index*4+c]*art[index*4+3]+127)//255
                        value=clean[80+index*4+2-c]*(1-coverage)+ink/max(opacity,1e-8)*coverage
                        self.assertLessEqual(abs(value-expected),1.1,(row['Face'],index,c))
                for index,r,g,b,a in row['BackgroundSamples']:
                    self.assertEqual(list(clean[80+index*4:84+index*4]),[b,g,r,a])

    def test_kitty_display_name_is_unambiguous(self):
        self.assertEqual(self.designs['clan-marks']['Name'],'Kitty Clan Mark')

    def test_replacement_ears_remove_native_full_mesh_triangles(self):
        report=json.loads((ROOT/'docs/ear-geometry-validation.json').read_text(encoding='utf8'))
        self.assertEqual(set(report),set(self.catalogue['Models']))
        for game,recipe in self.catalogue['Models'].items():
            with self.subTest(model=game):
                row=report[game]
                for key in ['SourceHash','ResultHash','EarlessHash','HiddenEarRanges']:
                    self.assertEqual(recipe[key],row[key])
                self.assertRegex(recipe['EarlessHash'],r'^[0-9a-f]{64}$')
                ranges=recipe['HiddenEarRanges'];end=0
                for offset,size in ranges:
                    self.assertGreaterEqual(offset,end);self.assertEqual(offset%2,0)
                    self.assertGreater(size,0);self.assertEqual(size%6,0);end=offset+size
                self.assertEqual(row['RemovedTriangles'],sum(size//6 for _,size in ranges))
                if ranges:self.assertNotEqual(recipe['EarlessHash'],recipe['ResultHash'])
        hair=report['chara/human/c0801/obj/hair/h0115/model/c0801h0115_hir.mdl']
        self.assertEqual(hair['RemovedTriangles'],448)
        self.assertEqual(sum(size//6 for _,size in hair['HiddenEarRanges'][:2]),238)

    def test_wolfy_uses_the_same_palette_as_kitty(self):
        clan=self.designs['clan-marks']
        self.assertEqual(list(clan['Colors']),['Hair','Highlights','Sun Light','Sun Dark','Moon Two-tone','Moon Muted','Moon Light'])
        for id in ['jxt-wolfy','jxt-wolfy-no-collarbone']:
            d=self.designs[id]
            self.assertEqual(d['SharedPalette'],'clan-marks');self.assertEqual(d['Colors'],clan['Colors'])
            self.assertEqual(d['ColorChannels'],clan['ColorChannels']);self.assertEqual(d['CustomDefaults'],clan['CustomDefaults'])
            self.assertTrue(d['PaletteImages']['Moon Two-tone']);self.assertTrue(d['CustomMasks'])

    def test_hair_115_scalp_patches_close_roots_without_native_ears(self):
        import numpy as np
        from collections import Counter
        report=json.loads((ROOT/'docs/hair-coverage-validation.json').read_text(encoding='utf8'))
        recipe=self.catalogue['Models'][report['Model']]
        for key in ['SourceHash','ResultHash','EarlessHash','ScalpHash','ScalpPatch']:
            self.assertEqual(recipe[key],report[key])
        self.assertEqual(report['MinimumAlpha'],255);self.assertEqual(report['OpaqueSamples'],13750)
        checks=report['Checks'];self.assertEqual(Counter(c['Lod'] for c in checks),{0:2,1:2,2:2})
        for check in checks:
            self.assertTrue(check['BoundarySkinningVerified'] and check['BoundaryUvVerified'] and check['HatMorphVerified'])
            points=np.array(check['Positions']);normals=np.array(check['Normals']);tri=np.array(check['Triangles'])
            self.assertEqual(len(tri),len(points)-2);self.assertEqual(check['VisibilityMask'],3)
            cross=np.cross(points[tri[:,1]]-points[tri[:,0]],points[tri[:,2]]-points[tri[:,0]])
            self.assertTrue(np.all(np.sum(cross*normals[tri].mean(1),axis=1)>0))
            edges=Counter(tuple(sorted((int(t[i]),int(t[(i+1)%3])))) for t in tri for i in range(3))
            self.assertTrue(all(n in [1,2] for n in edges.values()))
            self.assertEqual({e for e,n in edges.items() if n==1},{tuple(sorted((i,(i+1)%len(points)))) for i in range(len(points))})
        with zipfile.ZipFile(ROOT/'assets/appearance.zip') as pack:
            self.assertEqual(hashlib.sha256(pack.read(recipe['ScalpPatch'])).hexdigest(),self.catalogue['Hashes'][recipe['ScalpPatch']])
    def test_all_converted_options_use_shaders_and_remain_credited(self):
        for d in self.designs.values():
            with self.subTest(design=d['Name']):
                self.assertEqual(d['Method'],1);self.assertFalse(d['TextureOptions'])
                self.assertTrue(d.get('Masks') or d.get('DiffuseMasks'))
                self.assertTrue(d['Author']);self.assertTrue(d['Website'].startswith('https://ko-fi.com/'))
                self.assertEqual(len(d['CustomDefaults']),len(d['ColorChannels']))
                self.assertTrue(all(re.fullmatch('#[0-9A-Fa-f]{6}',c) for c in d['CustomDefaults']))
    def test_original_multicolour_clan_palettes_are_shader_artwork(self):
        clan=self.designs['clan-marks']
        for preset in ['Moon Two-tone','Moon Muted','Moon Light']:self.assertTrue(clan['PaletteImages'][preset])
        self.assertGreaterEqual(len(clan['ColorChannels']),2)
        self.assertGreaterEqual(len(self.designs['jxt-rosebud']['ColorChannels']),2)
        self.assertTrue(clan['CustomMasks'])
    def test_alternative_uv_layouts_are_not_lost(self):
        self.assertTrue(any('/obj/body/' in path for path in self.designs['jxt-hocus-sym']['DiffuseMasks']))
        self.assertTrue(any(path.endswith('_b_d.tex') for path in self.designs['jxt-starchild-tbse']['DiffuseMasks']))
        self.assertTrue(any(path.endswith('_base.tex') for path in self.designs['jxt-starchild-tbse']['DiffuseMasks']))
        self.assertTrue(self.catalogue['MaterialLayouts'])

if __name__=='__main__':unittest.main()
