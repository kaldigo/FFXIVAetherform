import unittest
import numpy as np
from array_archive import cache_arrays

class CountedArchive:
    files=['position','normal','unusedWeights']
    def __init__(self):self.reads={};self.values={k:np.arange(3) for k in self.files}
    def __getitem__(self,key):self.reads[key]=self.reads.get(key,0)+1;return self.values[key]
    def __contains__(self,key):raise AssertionError('Membership must not read archive members')

class ArrayArchiveTests(unittest.TestCase):
    def test_repeated_members_read_once_without_loading_unused_payload(self):
        source=CountedArchive();data=cache_arrays(source)
        self.assertIn('normal',data)
        self.assertEqual(source.reads,{})
        for _ in range(10):self.assertIs(data['position'],source.values['position'])
        self.assertEqual(source.reads,{'position':1})
        self.assertIs(cache_arrays(data),data)
        self.assertEqual(list(data),source.files)

    def test_dictionary_stays_zero_copy(self):
        source={'position':np.arange(3)}
        self.assertIs(cache_arrays(source),source)
