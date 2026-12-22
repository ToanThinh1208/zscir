import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from tools.dataset_workflow import VG, VG_BYTES, fetch


class VGFetch(unittest.TestCase):
    def test_resume_after_disconnect(self):
        url = VG + "images.zip"
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("VG_100K/1.jpg", b"test")
        raw = data.getvalue()
        offsets = []

        def open_range(req, timeout):
            start = int(req.get_header("Range")[6:].split("-")[0])
            offsets.append(start)
            result = io.BytesIO(raw[start:12] if len(offsets) == 1 else raw[start:])
            result.status = 206
            result.headers = {"Content-Range": f"bytes {start}-{len(raw) - 1}/{len(raw)}"}
            return result

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(VG_BYTES, {url: len(raw)}),
            patch("urllib.request.urlopen", side_effect=open_range),
            patch("time.sleep"),
        ):
            path = Path(folder) / "images.zip"
            path.with_suffix(".zip.part").write_bytes(raw[:5])
            self.assertEqual(fetch(url, path).read_bytes(), raw)
            self.assertEqual(offsets, [5, 12])
            self.assertFalse(path.with_suffix(".zip.part").exists())

    def test_ignored_range_keeps_partial(self):
        response = io.BytesIO(b"entire response")
        response.status = 200
        response.headers = {}
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("urllib.request.urlopen", return_value=response),
        ):
            path = Path(folder) / "images2.zip"
            part = path.with_suffix(".zip.part")
            part.write_bytes(b"prefix")
            with self.assertRaises(ValueError):
                fetch(VG + path.name, path)
            self.assertEqual(part.read_bytes(), b"prefix")
            self.assertFalse(path.exists())
