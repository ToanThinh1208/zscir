"""Refresh the notebook's offline payload from versioned sources, using the stdlib."""

import base64
import hashlib
import json
import zlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
path = root / "notebook/ZSCIR_Kaggle_Colab.ipynb"
book = json.loads(path.read_text(encoding="utf8"))
files = {
    p.relative_to(root).as_posix(): p.read_text(encoding="utf8")
    for pattern in ("baseline/*.py", "zscir/*.py", "config/*.json", "requirements*.txt")
    for p in sorted(root.glob(pattern))
}
raw = json.dumps(files, sort_keys=True).encode("utf8")
blob = base64.b64encode(zlib.compress(raw, 9)).decode()
sha = hashlib.sha256(raw).hexdigest()
src = book["cells"][0]["source"]
for i, line in enumerate(src):
    if line.startswith("    unpack_source("):
        src[i] = f'    unpack_source("{sha}", "{blob}")\n'
        break
else:
    raise ValueError("Notebook is missing the payload call")
path.write_text(json.dumps(book, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
