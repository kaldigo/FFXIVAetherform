"""Content regressions for the supplied JxT designs and original colour choices."""
import hashlib,json,re,unittest,zipfile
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

    def test_kitty_display_name_is_unambiguous(self):
        self.assertEqual(self.designs['clan-marks']['Name'],'Kitty Clan Mark')

    def test_wolfy_uses_the_same_palette_as_kitty(self):
        clan=self.designs['clan-marks']
        self.assertEqual(list(clan['Colors']),['Hair','Highlights','Sun Light','Sun Dark','Moon Two-tone','Moon Muted','Moon Light'])
        for id in ['jxt-wolfy','jxt-wolfy-no-collarbone']:
            d=self.designs[id]
            self.assertEqual(d['SharedPalette'],'clan-marks');self.assertEqual(d['Colors'],clan['Colors'])
            self.assertEqual(d['ColorChannels'],clan['ColorChannels']);self.assertEqual(d['CustomDefaults'],clan['CustomDefaults'])
            self.assertTrue(d['PaletteImages']['Moon Two-tone']);self.assertTrue(d['CustomMasks'])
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
