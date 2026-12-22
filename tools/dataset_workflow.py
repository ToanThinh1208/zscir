"""Build portable per-benchmark folders, using the same readers as inference."""

import json
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request
import zipfile
import zlib
from http.client import HTTPException
from pathlib import Path

from zscir.common import digest, file_hash, save
from zscir.data import load_dataset, relative_path, validate_images

NAMES = ("cirr", "circo", "fashioniq", "genecis")
WISER = "aecb71b8cfd5a3d40027df2355e0cca9cfeeb022"
# Path-style HTTPS avoids wildcard certificate mismatch on dotted S3 bucket names.
COCO = "https://s3.amazonaws.com/images.cocodataset.org/"
COCO_ALT = "https://images.cocodataset.org/"
INDEX_SHA256 = "cb309a407afa544ebf011d2c856258dbd55b6ff899c3b97a11f66696c522601b"
VG = "https://cs.stanford.edu/people/rak248/VG_100K_2/"
SOURCES = {
    "cirr": "Cuberick-Orion/CIRR/2276fba2d2c53862c8ae79ea18e1f1ae03719f56",
    "circo": "miccunifi/CIRCO/ba9a9346a8840513bc5d0beccdaf6dd0f5c3c6fa",
    "fashioniq": "XiaoxiaoGuo/fashion-iq/f71b16c3b09ef03b02c0fed160fa072fb3b8aa16",
    "genecis": "facebookresearch/genecis/0c5c968c01b8ccffcc0990af2b430d21d7a12f49",
}
FILES = {
    "cirr": [
        f"{folder}/{prefix}.rc2.{split}.json"
        for split in ("train", "val")
        for folder, prefix in (("captions", "cap"), ("image_splits", "split"))
    ],
    "fashioniq": [
        f"{folder}/{prefix}.{group}.val.json"
        for group in ("dress", "shirt", "toptee")
        for folder, prefix in (("captions", "cap"), ("image_splits", "split"))
    ],
    "circo": ["annotations/val.json"],
    "genecis": [
        f"genecis/{task}.json"
        for task in ("focus_attribute", "focus_object", "change_object", "change_attribute")
    ],
}
INDEX = "annotations/image_info_unlabeled2017.json"


# Sizes from Stanford Content-Range. Never append a full response to a partial ZIP.
VG_BYTES = {VG + "images.zip": 9731705982, VG + "images2.zip": 5471658058}


def _vg_range(url, part, start, end, total):
    req = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    )
    with urllib.request.urlopen(req, timeout=90) as response:
        actual = response.headers.get("Content-Range")
        if response.status != 206 or actual != f"bytes {start}-{end}/{total}":
            raise ValueError(
                f"Máy chủ không trả đúng vùng byte {start}-{end}: {response.status}, {actual}. Giữ nguyên {part}"
            )
        with part.open("ab") as stream:
            remaining = end - start + 1
            while remaining:
                block = response.read(min(1024**2, remaining))
                if not block:
                    raise ConnectionError("Stanford đóng kết nối sớm")
                stream.write(block)
                remaining -= len(block)


def _fetch_vg(url, path, part):
    total = VG_BYTES[url]
    failures = 0
    while True:
        start = part.stat().st_size if part.exists() else 0
        if start > total:
            raise ValueError(f"File tải dở vượt kích thước dự kiến: {part}")
        if start == total:
            break
        end = min(total, start + 64 * 1024**2) - 1
        print(f"{path.name}: {start:,}/{total:,} bytes ({100 * start / total:.1f}%)", flush=True)
        try:
            _vg_range(url, part, start, end, total)
        except (OSError, HTTPException) as exc:
            failures += 1
            if (
                failures >= 8
                or isinstance(exc, (PermissionError, FileNotFoundError))
                or getattr(exc, "errno", None) == 28
            ):
                raise RuntimeError(f"Tải {url} gián đoạn. Giữ {part} để chạy tiếp. {exc}") from exc
            delay = min(2**failures, 30)
            print(f"{exc}. Thử lại sau {delay}s", flush=True)
            time.sleep(delay)
        else:
            failures = 0
    with zipfile.ZipFile(part) as archive:
        if not archive.namelist():
            raise ValueError(f"ZIP rỗng: {part}")
    part.replace(path)
    print(f"{path.name}: 100%", flush=True)
    return path


def fetch(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    is_index = url in {host + "annotations/image_info_unlabeled2017.zip" for host in (COCO, COCO_ALT)}
    if path.is_file():
        if is_index and file_hash(path) != INDEX_SHA256:
            raise ValueError(f"SHA-256 không khớp. Hãy di chuyển file cache rồi thử lại: {path}")
        return path
    part = path.with_suffix(path.suffix + ".part")
    if url in VG_BYTES:
        return _fetch_vg(url, path, part)
    urls = [url]
    if url.startswith(COCO):
        urls.append(COCO_ALT + url[len(COCO) :])
    for source in urls:
        print("Downloading", source, flush=True)
        result = subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "-fsSL",
                "--retry",
                "4",
                "--retry-delay",
                "3",
                "--connect-timeout",
                "30",
                "-C",
                "-",
                "-o",
                str(part),
                source,
            ],
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        if result.returncode == 0:
            if is_index and file_hash(part) != INDEX_SHA256:
                raise ValueError(f"SHA-256 không khớp. Hãy di chuyển file tải dở rồi thử lại: {part}")
            part.replace(path)
            return path
        detail = f"curl {result.returncode} ({source}): {result.stderr.strip()}"
        if result.returncode == 60:
            detail += " Kiểm tra chứng chỉ HTTPS, đồng hồ máy và CA của proxy."
        if source == urls[-1] or result.returncode not in (6, 7, 22, 28, 35, 60):
            raise RuntimeError(detail)
        print(detail, flush=True)


def metadata(name, root):
    for rel in FILES[name]:
        path = fetch(f"https://raw.githubusercontent.com/{SOURCES[name]}/{rel}", root / rel)
        json.loads(path.read_text(encoding="utf8"))


def unpack_zip(path, root, select):
    with zipfile.ZipFile(path) as archive:
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            rel = select(Path(entry.filename).name)
            if rel is None:
                continue
            dest = root / relative_path(str(rel))
            if dest.is_file() and dest.stat().st_size == entry.file_size:
                with dest.open("rb") as existing:
                    crc = 0
                    for chunk in iter(lambda: existing.read(1024 * 1024), b""):
                        crc = zlib.crc32(chunk, crc)
                if crc == entry.CRC:
                    continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            with archive.open(entry) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out)
            tmp.replace(dest)


def unpack_fashioniq(path, root, ids):
    """WISER wraps images.tar.gz inside a solid 7z. Also accept flat mirrors."""
    import py7zr

    missing = set(ids)
    images = root / "images"
    images.mkdir(exist_ok=True, parents=True)

    def wanted(item):
        return item.suffix.lower() in (".jpg", ".jpeg", ".png") and item.stem in missing

    with tempfile.TemporaryDirectory(dir=root) as work:
        tmp = Path(work).resolve()
        with py7zr.SevenZipFile(path) as archive:
            names = archive.getnames()
            nested = [n for n in names if Path(n).name == "images.tar.gz"]
            targets = nested or [n for n in names if wanted(Path(n))]
            if not targets:
                raise ValueError(
                    f"Thiếu images.tar.gz và ảnh FashionIQ trong {path}. Các file đầu: {names[:5]}"
                )
            for n in targets:
                relative_path(n)
            print(f"FashionIQ: giải nén {len(targets)} file từ {path.name}", flush=True)
            archive.extract(path=tmp, targets=targets)
        for n in targets:
            src = tmp / n
            if src.is_symlink() or not src.resolve().is_relative_to(tmp) or not src.is_file():
                raise ValueError(n)
            if not nested:
                if wanted(src):
                    src.replace(images / src.name)
                    missing.remove(src.stem)
                continue
            # Stream the inner tar. Never unpack arbitrary member paths or links.
            with tarfile.open(src, mode="r|gz", bufsize=1024 * 1024) as tar:
                for member in tar:
                    item = Path(member.name)
                    if not member.isfile() or not wanted(item):
                        continue
                    relative_path(member.name)
                    stage = tmp / "current-image.part"
                    with tar.extractfile(member) as source, stage.open("wb") as dest:
                        shutil.copyfileobj(source, dest)
                    stage.replace(images / item.name)
                    missing.remove(item.stem)
                    if len(missing) % 2000 == 0:
                        print(f"FashionIQ: {len(ids) - len(missing)}/{len(ids)}", flush=True)
                    if not missing:
                        break
    if missing:
        raise ValueError(
            f"FashionIQ thiếu {len(missing)}/{len(ids)} ASIN trong {path}. Ví dụ: {sorted(missing)[:8]}"
        )


def install(name, root, cache, keep=False):
    metadata(name, root)
    cache.mkdir(exist_ok=True, parents=True)
    sources = []

    def extract(url, select):
        path = fetch(url, cache / url.split("/")[-1])
        unpack_zip(path, root, select)
        sources.append(url)
        if not keep:
            path.unlink()

    if name in ("cirr", "fashioniq"):
        filename = "CIRR.zip" if name == "cirr" else "fashion-iq.7z"
        url = f"https://huggingface.co/datasets/Physicsmile/WISER/resolve/{WISER}/{filename}"
        if name == "cirr":
            paths = {}
            for split in ("train", "val"):
                for rel in json.loads(
                    (root / f"image_splits/split.rc2.{split}.json").read_text()
                ).values():
                    paths[Path(rel).name] = rel
            extract(url, paths.get)
        else:
            path = fetch(url, cache / filename)
            ids = set()
            for rel in FILES[name]:
                if rel.startswith("image_splits"):
                    ids.update(json.loads((root / rel).read_text()))
            unpack_fashioniq(path, root, ids)
            sources.append(url)
            if not keep:
                path.unlink()
    elif name == "circo":
        extract(
            COCO + "annotations/image_info_unlabeled2017.zip",
            lambda f: INDEX if f == Path(INDEX).name else None,
        )
        extract(
            COCO + "zips/unlabeled2017.zip",
            lambda f: "unlabeled2017/" + f if f.endswith(".jpg") else None,
        )
    elif name == "genecis":
        ds = load_dataset(name, root, "full")
        vg = {s.path.name for s in ds.gallery.values() if s.crop is not None}
        coco = {s.path.name for s in ds.gallery.values() if s.crop is None}
        for part in ("images.zip", "images2.zip"):
            extract(VG + part, lambda f: "vg/" + f if f in vg else None)
        extract(COCO + "zips/val2017.zip", lambda f: "val2017/" + f if f in coco else None)
    save(
        root / "sources.json",
        dict(
            images=sources,
            annotations=SOURCES[name],
            files={p: file_hash(root / p) for p in FILES[name]},
        ),
    )


def check(name, root, out):
    # An interrupted or failed recheck must not advertise an earlier success.
    (out / "verified.json").unlink(missing_ok=True)
    summary = {}
    for mode in ["smoke", "full"] if name == "cirr" else ["full"]:
        ds = load_dataset(name, root, mode)
        summary[ds.split] = dict(
            gallery=len(ds.gallery),
            queries_checked=len(ds.queries),
            query_ids_sha256=digest(sorted(ds.labels)),
            images_sha256=validate_images(ds, out / f"errors_{mode}.csv"),
        )
    save(out / "verified.json", summary)
    return summary
