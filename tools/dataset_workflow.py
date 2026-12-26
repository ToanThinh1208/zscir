"""Build portable per-benchmark folders, using the same readers as inference."""

import csv
import json
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request
import zipfile
import zlib
from collections import defaultdict
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path

from PIL import Image

from zscir import cirr
from zscir.cirr import CIRR_COUNTS, CIRR_SPLITS
from zscir.common import digest, file_hash, read, save
from zscir.data import InferenceDataset, load_dataset, read_json, relative_path, validate_images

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
        for split in CIRR_SPLITS
        for folder, prefix in (("captions", "cap"), ("image_splits", "split"))
    ],
    "fashioniq": [
        f"{folder}/{prefix}.{group}.val.json"
        for group in ("dress", "shirt", "toptee")
        for folder, prefix in (("captions", "cap"), ("image_splits", "split"))
    ],
    "circo": ["annotations/val.json", "annotations/test.json"],
    "genecis": [
        f"genecis/{task}.json"
        for task in ("focus_attribute", "focus_object", "change_object", "change_attribute")
    ],
}
INDEX = "annotations/image_info_unlabeled2017.json"
CIRR_RAW_GUIDE = "https://cirr.zheyuanliu.me/raw-image-download"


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


def _validate_cirr_metadata(rel: str, payload) -> None:
    if rel.startswith("captions/"):
        split = Path(rel).stem.split(".")[-1]
        if not isinstance(payload, list) or not payload:
            raise ValueError(f"CIRR captions {rel} must be a non-empty JSON list")
        required = ("pairid", "reference", "caption", "img_set")
        if split in ("train", "val"):
            required = (*required, "target_hard")
        for idx, row in enumerate(payload):
            if not isinstance(row, dict):
                raise ValueError(f"CIRR captions {rel}[{idx}] must be an object")
            for key in required:
                if key not in row:
                    raise ValueError(f"CIRR captions {rel}[{idx}] missing required key {key!r}")
            img_set = row["img_set"]
            if not isinstance(img_set, dict) or not isinstance(img_set.get("members"), list):
                raise ValueError(f"CIRR captions {rel}[{idx}] has invalid img_set.members")
    elif rel.startswith("image_splits/"):
        if not isinstance(payload, dict) or not payload:
            raise ValueError(f"CIRR image split {rel} must be a non-empty JSON object")
        for iid, target in payload.items():
            if not isinstance(iid, str) or not iid.strip():
                raise ValueError(f"CIRR image split {rel} has invalid image ID {iid!r}")
            relative_path(target)


def metadata(name, root):
    for rel in FILES[name]:
        path = fetch(f"https://raw.githubusercontent.com/{SOURCES[name]}/{rel}", root / rel)
        payload = read_json(path)
        if name == "cirr":
            _validate_cirr_metadata(rel, payload)


def _write_csv(path: Path, header: tuple[str, ...], rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def _is_valid_png(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as image:
            with image.convert("RGB") as decoded:
                decoded.load()
        return True
    except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
        return False


def _copy_if_needed(src: Path, dest: Path) -> bool:
    """Copy `src` to `dest` atomically only when missing, corrupt, or content differs."""
    if not _is_valid_png(src):
        return False
    if dest.is_file() and dest.stat().st_size == src.stat().st_size:
        if file_hash(dest) == file_hash(src) and _is_valid_png(dest):
            return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    shutil.copy2(src, tmp)
    tmp.replace(dest)
    return True


def build_cirr_path_map(root: Path) -> tuple[dict[str, dict[str, str]], dict[str, tuple[str, str]]]:
    """Read all three CIRR RC2 image_splits JSONs and enforce safe unique target paths."""
    root_resolved = Path(root).resolve()
    by_split: dict[str, dict[str, str]] = {}
    by_basename: dict[str, tuple[str, str]] = {}
    for split in CIRR_SPLITS:
        split_file = Path(root) / "image_splits" / f"split.rc2.{split}.json"
        mapping = read_json(split_file)
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"CIRR {split} split JSON must be a non-empty object: {split_file}")
        split_map: dict[str, str] = {}
        for iid, raw_rel in mapping.items():
            if not isinstance(iid, str) or not iid.strip():
                raise ValueError(f"Invalid image ID {iid!r} in {split_file}")
            rel = relative_path(raw_rel)
            dest = (root_resolved / rel).resolve()
            if not dest.is_relative_to(root_resolved):
                raise ValueError(f"Image path escapes dataset root: {raw_rel!r}")
            rel_posix = rel.as_posix()
            basename = rel.name
            existing = by_basename.get(basename)
            if existing is not None and existing[1] != rel_posix:
                raise ValueError(
                    f"Duplicate CIRR PNG basename {basename!r} maps to different paths: "
                    f"{existing[1]} ({existing[0]}) vs {rel_posix} ({split})"
                )
            by_basename[basename] = (split, rel_posix)
            split_map[iid] = rel_posix
        by_split[split] = split_map
    return by_split, by_basename


def _find_missing_cirr(
    root: Path, by_split: dict[str, dict[str, str]], *, verify_decode: bool = False
) -> dict[str, list[tuple[str, str]]]:
    root = Path(root)
    missing: dict[str, list[tuple[str, str]]] = {s: [] for s in CIRR_SPLITS}
    for split in CIRR_SPLITS:
        for iid, rel in by_split[split].items():
            dest = root / rel
            if not dest.is_file() or dest.stat().st_size == 0 or (verify_decode and not _is_valid_png(dest)):
                missing[split].append((iid, rel))
    return missing


def seed_cirr_from_existing(
    existing_dir: Path, root: Path, by_split: dict[str, dict[str, str]]
) -> int:
    """Copy valid images listed in `by_split` from an existing read-only directory into staging."""
    src_root = Path(existing_dir)
    if (src_root / "cirr" / "captions").is_dir():
        src_root = src_root / "cirr"
    if not src_root.is_dir():
        raise FileNotFoundError(f"EXISTING_CIRR_DIR không tồn tại: {existing_dir}")
    copied = 0
    for split in CIRR_SPLITS:
        for _, rel in by_split[split].items():
            src = src_root / rel
            if src.is_file() and _copy_if_needed(src, Path(root) / rel):
                copied += 1
    return copied


def _validate_zip_readable(zip_path: Path) -> bool:
    if not zip_path.is_file() or zip_path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(zip_path) as archive:
            return bool(archive.namelist())
    except (OSError, zipfile.BadZipFile, zipfile.LargeZipFile):
        return False


def inventory_cirr_archive(
    zip_path: Path,
    by_split: dict[str, dict[str, str]],
    report_csv: Path,
) -> dict[str, object]:
    """Compare CIRR ZIP entries against all three split JSONs and write archive_inventory.csv."""
    if not _validate_zip_readable(zip_path):
        raise ValueError(f"ZIP nguồn lỗi, rỗng hoặc tải dở: {zip_path}")
    entries_by_name: dict[str, list[str]] = defaultdict(list)
    with zipfile.ZipFile(zip_path) as archive:
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            entries_by_name[Path(entry.filename).name].append(entry.filename)

    rows: list[tuple[str, int, int, int, int]] = []
    summary: dict[str, dict[str, int]] = {}
    dup_needed: set[str] = set()
    for split in CIRR_SPLITS:
        needed = {Path(rel).name for rel in by_split[split].values()}
        expected = len(needed)
        found = sum(1 for name in needed if name in entries_by_name)
        missing = expected - found
        dups = [name for name in needed if len(entries_by_name.get(name, ())) > 1]
        dup_needed.update(dups)
        summary[split] = dict(
            expected=expected,
            found=found,
            missing=missing,
            duplicate=len(dups),
        )
        rows.append((split, expected, found, missing, len(dups)))

    _write_csv(report_csv, ("split", "expected", "found", "missing", "duplicate"), rows)
    return {"splits": summary, "duplicates": sorted(dup_needed)}


def _fill_missing_from_source(
    source_path: Path, root: Path, missing_items: list[tuple[str, str]]
) -> int:
    """Populate missing CIRR images from a supplemental folder or ZIP (CIRR_TEST_SOURCE)."""
    source_path = Path(source_path)
    wanted = {Path(rel).name: rel for _, rel in missing_items}
    if not wanted:
        return 0
    if source_path.is_file() and _validate_zip_readable(source_path):
        seen_names: dict[str, list[str]] = defaultdict(list)
        with zipfile.ZipFile(source_path) as archive:
            for entry in archive.infolist():
                if entry.is_dir():
                    continue
                name = Path(entry.filename).name
                if name in wanted:
                    seen_names[name].append(entry.filename)
        collisions = {k: v for k, v in seen_names.items() if len(v) > 1}
        if collisions:
            sample = ", ".join(f"{k} ({len(v)} entries)" for k, v in sorted(collisions.items())[:8])
            raise ValueError(f"Trùng basename trong {source_path.name}: {sample}")
        unpack_zip(source_path, Path(root), wanted.get)
        return len(seen_names)
    if source_path.is_dir():
        matches: dict[str, list[Path]] = defaultdict(list)
        for candidate in source_path.rglob("*"):
            if candidate.is_file() and candidate.name in wanted:
                matches[candidate.name].append(candidate)
        copied = 0
        for name, paths in sorted(matches.items()):
            if len(paths) > 1:
                hashes = {file_hash(p) for p in paths}
                if len(hashes) > 1:
                    raise ValueError(
                        f"Trùng basename khác nội dung trong {source_path}: {name} -> {[str(p) for p in paths]}"
                    )
            if _copy_if_needed(paths[0], Path(root) / wanted[name]):
                copied += 1
        return copied
    raise FileNotFoundError(f"CIRR_TEST_SOURCE không hợp lệ hoặc ZIP lỗi: {source_path}")


def unpack_zip(path, root, select):
    root_resolved = Path(root).resolve()
    with zipfile.ZipFile(path) as archive:
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            rel = select(Path(entry.filename).name)
            if rel is None:
                continue
            dest = root_resolved / relative_path(str(rel))
            if not dest.resolve().is_relative_to(root_resolved):
                raise ValueError(f"Archive member escapes target directory: {rel!r}")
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


def _fetch_valid_zip(url: str, path: Path) -> Path:
    """Fetch a ZIP archive and re-download if an existing cached copy is corrupt/truncated."""
    if path.exists() and not _validate_zip_readable(path):
        print(f"Cache ZIP lỗi hoặc tải dở, sẽ tải lại: {path}", flush=True)
        path.unlink(missing_ok=True)
    fetched = fetch(url, path)
    if not _validate_zip_readable(fetched):
        raise ValueError(f"ZIP nguồn tải về bị lỗi hoặc rỗng: {fetched}")
    return fetched


def install(name, root, cache, keep=False, *, test_source=None, existing_dir=None):
    root = Path(root)
    cache = Path(cache)
    metadata(name, root)
    cache.mkdir(exist_ok=True, parents=True)
    sources = []

    def extract(url, select):
        path = fetch(url, cache / url.split("/")[-1])
        unpack_zip(path, root, select)
        sources.append(url)
        if not keep:
            path.unlink()

    if name == "cirr":
        by_split, by_basename = build_cirr_path_map(root)
        checks_dir = root / "checks"
        checks_dir.mkdir(parents=True, exist_ok=True)
        if existing_dir is not None:
            copied = seed_cirr_from_existing(Path(existing_dir), root, by_split)
            sources.append(f"existing:{Path(existing_dir).name}")
            print(f"CIRR: đã sao chép {copied} ảnh hợp lệ từ EXISTING_CIRR_DIR", flush=True)

        missing_by_split = _find_missing_cirr(root, by_split, verify_decode=True)
        if any(missing_by_split.values()):
            filename = "CIRR.zip"
            url = f"https://huggingface.co/datasets/Physicsmile/WISER/resolve/{WISER}/{filename}"
            zip_path = _fetch_valid_zip(url, cache / filename)
            inv = inventory_cirr_archive(zip_path, by_split, checks_dir / "archive_inventory.csv")
            if inv["duplicates"]:
                sample = ", ".join(inv["duplicates"][:10])
                raise ValueError(
                    f"CIRR.zip có basename trùng cho ảnh cần lấy ({len(inv['duplicates'])}): {sample}"
                )
            selector = {bn: rel for bn, (_, rel) in by_basename.items()}.get
            unpack_zip(zip_path, root, selector)
            sources.append(url)
            if not keep:
                zip_path.unlink()

        missing_by_split = _find_missing_cirr(root, by_split, verify_decode=False)
        missing_test1 = missing_by_split["test1"]
        if missing_test1:
            _write_csv(checks_dir / "missing_test1.csv", ("image_id", "relative_path"), missing_test1)
            if test_source is not None:
                filled = _fill_missing_from_source(Path(test_source), root, missing_test1)
                sources.append(f"cirr_test_source:{Path(test_source).name}")
                print(f"CIRR test1: bổ sung {filled} ảnh từ CIRR_TEST_SOURCE", flush=True)
                missing_by_split = _find_missing_cirr(root, by_split, verify_decode=False)
                _write_csv(
                    checks_dir / "missing_test1.csv",
                    ("image_id", "relative_path"),
                    missing_by_split["test1"],
                )

        save(
            root / "sources.json",
            dict(
                images=sources,
                annotations=SOURCES[name],
                files={p: file_hash(root / p) for p in FILES[name]},
            ),
        )
        still_missing = {s: len(items) for s, items in missing_by_split.items() if items}
        if still_missing:
            detail = ", ".join(f"{s}: {count}" for s, count in still_missing.items())
            raise RuntimeError(
                f"CIRR còn thiếu ảnh ({detail}). Giữ nguyên staging và cache để chạy tiếp. "
                f"Xem {checks_dir / 'missing_test1.csv'} (nếu thiếu test1), gắn CIRR_TEST_SOURCE "
                f"hoặc làm theo {CIRR_RAW_GUIDE}"
            )
        return

    if name == "fashioniq":
        filename = "fashion-iq.7z"
        url = f"https://huggingface.co/datasets/Physicsmile/WISER/resolve/{WISER}/{filename}"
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


def check(name, root, out, *, strict=True):
    root = Path(root)
    out = Path(out)
    # An interrupted or failed recheck must not advertise an earlier success.
    (out / "verified.json").unlink(missing_ok=True)
    summary = {}
    if name == "cirr":
        for split in CIRR_SPLITS:
            ds = cirr.read_split(root, split, strict=strict)
            ds.gallery = dict(sorted(ds.gallery.items()))
            ds.check(strict=strict)
            images_sha = validate_images(ds, out / f"errors_{split}.csv")
            summary[split] = dict(
                gallery=len(ds.gallery),
                queries_checked=len(ds.queries),
                query_ids_sha256=digest(sorted(q["id"] for q in ds.queries)),
                images_sha256=images_sha,
                errors=0,
            )
        sources_file = root / "sources.json"
        source_images = read(sources_file).get("images", []) if sources_file.is_file() else []
        summary["files"] = {rel: file_hash(root / rel) for rel in FILES["cirr"]}
        summary["revision"] = SOURCES["cirr"]
        summary["sources"] = source_images
        summary["created_at"] = datetime.now(timezone.utc).isoformat()
        summary["errors"] = 0
        save(out / "verified.json", summary)
        return summary

    for mode in ["full"]:
        ds = load_dataset(name, root, mode, strict=strict)
        summary[ds.split] = dict(
            gallery=len(ds.gallery),
            queries_checked=len(ds.queries),
            query_ids_sha256=digest(sorted(q["id"] for q in ds.queries)),
            images_sha256=validate_images(ds, out / f"errors_{mode}.csv"),
        )
    save(out / "verified.json", summary)
    return summary
