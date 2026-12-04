"""Read compressed array members once, without loading unrelated payloads."""
from collections.abc import Mapping


class CachedArrays(Mapping):
    def __init__(self,archive):
        self.archive=archive
        self.cache={}

    def __getitem__(self,key):
        if key not in self.cache:self.cache[key]=self.archive[key]
        return self.cache[key]

    def __iter__(self):return iter(self.archive.files)
    def __len__(self):return len(self.archive.files)
    def __contains__(self,key):return key in self.archive.files


def cache_arrays(data):
    """The caller retains archive ownership; dictionaries stay zero-copy."""
    return CachedArrays(data) if hasattr(data,'files') else data
