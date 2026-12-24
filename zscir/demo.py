"""Three analytic fixtures. No weights, photographs or benchmark observations."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .data import Dataset, ImageSpec

NAMES = ["A", "M1", "M2", "F", "x1", "x2", "x3"]
INSTRUCTION = "keep the white hat and blue shirt and add a bag"
PAIRS = [("white hat", "black hat"), ("blue shirt", "red shirt"), ("a bag", "no bag")]
PROBS = np.array([[0.95, 0.91, 0.12], [0.35, 0.62, 0.90], [0.89, 0.88, 0.85], [0.21, 0.83, 0.96]])


def dataset():
    gallery = {i: ImageSpec(Path(i)) for i in NAMES}
    queries = [
        dict(id=str(i), reference=f"x{i}", instruction=INSTRUCTION, group="toy") for i in range(1, 4)
    ]
    labels = {
        q["id"]: dict(targets=[target], members=NAMES[:4] + [q["reference"]])
        for q, target in zip(queries, ["M2", "F", "A"])
    }
    return Dataset("cirr", "synthetic", queries, labels, gallery, {"toy": sorted(NAMES[:4])})


def picture(name):
    im = Image.new("RGB", (1, 1))
    im.info["name"] = name
    return im


class DemoModels:
    def __init__(self):
        self.reset_stats()

    def reset_stats(self):
        self.stats = dict(calls=0, images=0, batches=0, clip_batches=0)

    def encode_images(self, images):
        self.stats["clip_batches"] += 1
        return np.eye(8, dtype=np.float32)[[NAMES.index(i.info["name"]) for i in images]]

    def encode_texts(self, texts):
        self.stats["clip_batches"] += 1
        result = []
        for text in texts:
            v = np.zeros(8)
            v[:4] = [0.35, 0.33, 0.27, 0.20]
            if text in ("rewrite x1", "rewrite x2"):
                v[:4] = [0.20, 0.28, 0.32, 0.35]
            if text.startswith("without feedback"):
                v[:4] = [0.21, 0.18, 0.20, 0.34]
            for j, (yes, no) in enumerate(PAIRS):
                if text in ("person with " + yes, "person with " + no):
                    p = PROBS[:, j]
                    v[:4] = 0.01 * np.log(p / (1 - p)) * (1 if text.endswith(yes) else -1)
            v[-1] = np.sqrt(1 - v @ v)
            result.append(v)
        return np.array(result, dtype=np.float32)

    def generate(self, task, images, **fields):
        self.stats["calls"] += 1
        self.stats["batches"] += 1
        self.stats["images"] += len(images)
        ref = images[0].info["name"] if images else ""
        def _demo_conditions():
            return [
                dict(
                    id=f"c{i}",
                    object="person",
                    attribute=yes,
                    role="add" if i == 3 else "keep",
                    evidence=yes,
                    positive="person with " + yes,
                    negative="person with " + no,
                )
                for i, (yes, no) in enumerate(PAIRS, 1)
            ]

        if task == "initial":
            obj = dict(q0="initial " + ref, conditions=_demo_conditions())
        elif task == "initial_q0":
            obj = dict(q0="initial " + ref)
        elif task == "initial_conditions":
            obj = dict(conditions=_demo_conditions())
        elif task in ("rewrite", "nofb"):
            obj = dict(q1=("rewrite " if task == "rewrite" else "without feedback ") + ref)
        elif task == "verify":
            name = images[1].info["name"]
            failed = {"A": "c3", "M1": "c1", "F": "c1" if ref == "x1" else None}.get(name)
            obj = {
                "verdicts": {
                    c["id"]: "fail" if c["id"] == failed else "pass" for c in fields["conditions"]
                }
            }
        elif task == "rerank_grid":
            count = int(fields["count"])
            order = list(range(1, count + 1))
            scores = {str(i): round(10.0 - 0.5 * (i - 1), 2) for i in order}
            obj = dict(ranking=order, scores=scores)
        elif task == "gmixer":
            obj = dict(description="rewrite " + ref, include=["a bag"], exclude=["a black hat"])
        else:
            obj = dict(caption="person with a white hat")
        return json.dumps(obj)
