"""Synthetic checks that figure builds cannot target the release directories."""

from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATHS = run_path(str(ROOT / "scripts/figure-build-paths.py"))
check_output = PATHS["checked_output"]


class BuildPathTest(unittest.TestCase):
    def test_repo_build_and_external_result_paths_are_accepted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "clone"
            root.mkdir()
            for path in (root / "figure-build" / "smoke", root.parent / "local-build"):
                self.assertEqual(check_output(root,path), path)
                self.assertFalse(path.exists())

    def test_all_archive_paths_rejected(self):
        for path in (ROOT, ROOT / "figures" / "revision3" / "tiff-600dpi",
                     ROOT / "data" / "figure-data-kt-nature-v31.json", ROOT / "results"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "not an archive path"):
                check_output(ROOT,path)

    def test_build_symlink_cannot_redirect_into_archive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "clone"
            archive = root / "figures"
            archive.mkdir(parents=True)
            local = root / "figure-build"
            local.symlink_to(archive,target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "not an archive path"):
                check_output(root,local/"manifest.json")

    def test_file_symlink_cannot_redirect_a_generated_derivative(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "clone"
            archive = root / "figures"
            local = root / "figure-build"
            archive.mkdir(parents=True)
            local.mkdir()
            destination = archive / "figure.pdf"
            output = local / "figure.pdf"
            output.symlink_to(destination)
            with self.assertRaisesRegex(ValueError, "refuses to overwrite a symbolic link"):
                PATHS["checked_artifact"](root, output)
            self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
