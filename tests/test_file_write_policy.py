from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
RAW = re.compile(r"\bFile\.(?:WriteAll\w+|AppendAll\w+|Move|Copy|Replace|Create|OpenWrite)\s*\(")

class FileWritePolicyTests(unittest.TestCase):
    def test_runtime_writes_use_publication_or_reviewed_staging(self):
        allowed = {('src/BodySetup.cs', 'File.Create(temporary)'): 'Unique download staging; size/hash verified before AtomicFile.Publish.', ('src/RuntimeBackendBootstrap.cs', 'File.Create(archive)'): 'Unique runtime archive staging; downloaded checksum verified before extraction.', ('src/RuntimeBackendBootstrap.cs', 'File.Create(file)'): 'Private extraction tree; paths and manifest hashes checked before directory publication.', ('src/RuntimeBackendBootstrap.cs', 'File.WriteAllTextAsync(Path.Combine(stage,".ready")'): 'Private ready marker; visible only after validated directory rename.', ('solver/StandardStandalonePublisher.cs', 'File.WriteAllBytes(target,bytes)'): 'Unique unpublished build tree; validated before mod publication.', ('solver/AnalyzedWriter.cs', 'File.WriteAllBytes(temporary,output);File.Move(temporary,job.Output,false)'): 'Unique job staging; create-only output deliberately refuses overwrite.'}
        seen = set()
        failures = []
        for folder in ['src', 'solver']:
            for path in (ROOT / folder).rglob('*.cs'):
                if path.name == 'AtomicFile.cs':
                    continue
                relative = path.relative_to(ROOT).as_posix()
                for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
                    if not RAW.search(line):
                        continue
                    matches = [key for key in allowed if key[0] == relative and key[1] in line]
                    if matches:
                        seen.update(matches)
                    else:
                        failures.append(f'{relative}:{number}: {line.strip()}')
        self.assertEqual(failures, [], 'Unreviewed direct file writes: ' + '\n'.join(failures))
        self.assertEqual(seen, set(allowed), 'Remove obsolete staging exceptions instead of expanding the allowlist silently.')
