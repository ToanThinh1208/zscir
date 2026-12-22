import io
import tarfile
import tempfile
import unittest
from pathlib import Path

try:
    import py7zr
except ImportError:
    py7zr = None

from tools.dataset_workflow import unpack_fashioniq


@unittest.skipUnless(py7zr, "Install py7zr for FashionIQ archive tests")
class FashionArchive(unittest.TestCase):
    def test_wiser_nested(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inner = root / "images.tar.gz"
            path = root / "fashion-iq.7z"
            with tarfile.open(inner, "w:gz") as tar:
                for name in ("images/unused.png", "images/B01.png", "images/B02.jpg"):
                    info = tarfile.TarInfo(name)
                    info.size = 3
                    tar.addfile(info, io.BytesIO(b"img"))
            with py7zr.SevenZipFile(path, "w") as archive:
                archive.write(inner, inner.name)
                archive.writestr(b"ignored", "captions.zip")
            unpack_fashioniq(path, root, {"B01", "B02"})
            self.assertEqual(
                sorted(p.name for p in (root / "images").iterdir()), ["B01.png", "B02.jpg"]
            )
            self.assertEqual((root / "images/B01.png").read_bytes(), b"img")
            with self.assertRaisesRegex(ValueError, "B03"):
                unpack_fashioniq(path, root, {"B01", "B03"})
            self.assertTrue(path.exists())

    def test_direct(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "fashion-iq.7z"
            with py7zr.SevenZipFile(path, "w") as archive:
                archive.writestr(b"img", "images/B01.png")
            unpack_fashioniq(path, root, {"B01"})
            self.assertEqual((root / "images/B01.png").read_bytes(), b"img")
