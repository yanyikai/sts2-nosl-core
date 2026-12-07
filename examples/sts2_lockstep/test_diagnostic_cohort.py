"""Regression checks for derived wire hashes and second-pass denominators; no engine is launched."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

from sts2_lockstep.diagnose_panel import digest, dump, unfinished_cohort
from sts2_lockstep.reproject import compressed_output


class DiagnosticCohort(unittest.TestCase):
    def test_gzip_reprojection_is_independent_of_filename_and_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / name for name in ("first.gz", "other.gz"))
            for path in (a, b):
                with compressed_output(path) as stream:
                    stream.write('{"type":"decision"}\n')
            self.assertEqual(digest(a), digest(b))

    def test_only_unmatched_after_every_earlier_receipt_and_its_wire_validate(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            base, panel, role = Path(tmp), 'b' * 64, 'IRONCLAD'
            store = base / 'diagnostics/builds'
            store.mkdir(parents=True)
            manifest = store / 'manifest.json'
            dlls = {'PolicyProbe.dll':'probe', 'Sts2Sim.Core.dll':'core'}
            dump(manifest, {'files':{'probe/'+k:v for k,v in dlls.items()}})
            old = digest(manifest)
            (store / old).mkdir()
            manifest.rename(store / old / 'manifest.json')
            new = store / ('c' * 64)
            wires = base / 'formal' / panel / 'wire' / role
            wires.mkdir(parents=True)
            for i, status in enumerate(('matched_terminal','candidate_difference')):
                key = f'{i:06}'
                wire = wires / (key + '.wire.gz')
                wire.write_bytes(b'private test input' + bytes([i]))
                bundle = base / 'diagnostics/results' / panel / old / role / key
                bundle.mkdir(parents=True)
                trace, report = bundle/'projected.jsonl.gz', bundle/'replay.json'
                trace.write_bytes(b'test output')
                finding = {'status':status, 'original_only':[], 'simulator_only':[]}
                dump(report, {'mode':'replay','character':role,'panel_index':i,'original_trace_sha256':digest(trace),
                              'simulator_assemblies_sha256':dlls,'first_difference':finding,'matched_original_steps':2})
                dump(bundle/'receipt.json', {'character':role,'panel_index':i,'panel_sha256':panel,'build_sha256':old,
                      'wire_sha256':digest(wire),'trace_sha256':digest(trace),'report_sha256':digest(report),
                      'original_decisions':2,'original_final_type':'terminal'})
            identities = [(role,0),(role,1)]
            self.assertEqual(unfinished_cohort(base,panel,new,old,identities), [(role,1)])
            (wires/'000000.wire.gz').write_bytes(b'changed excluded wire')
            with self.assertRaises(ValueError):
                unfinished_cohort(base,panel,new,old,identities)


if __name__ == '__main__':
    unittest.main()
