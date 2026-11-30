from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from lumen.experiment import Library, run


class TestLibrary(unittest.TestCase):
    def test_outages(self):
        report = run()
        self.assertEqual(report['correct_recoveries'], 1000)
        self.assertTrue(report['corruption_detected'])
        self.assertTrue(report['corruption_recovery'])

    def test_all_replicas_lost(self):
        with TemporaryDirectory() as tmp:
            library = Library(Path(tmp))
            key = library.add(b'fixture')
            with self.assertRaises(LookupError):
                library.read(key, frozenset(library.manifest[key]))

    def test_all_replicas_corrupt(self):
        with TemporaryDirectory() as tmp:
            library = Library(Path(tmp))
            key = library.add(b'fixture')
            for i in library.manifest[key]:
                (library.nodes[i] / key).write_bytes(b'wrong')
            with self.assertRaises(LookupError):
                library.read(key)
