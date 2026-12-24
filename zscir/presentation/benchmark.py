"""Build presentation tables from an existing archive without loading model weights."""

import json
import zipfile
from pathlib import Path

import pandas as pd

from ..reports import _METRICS

NAMES = dict(fashioniq="FashionIQ", circo="CIRCO", cirr="CIRR", genecis="GeneCIS")
GROUPS = {
    "fashioniq": {"dress": "Dress", "shirt": "Shirt", "toptee": "Toptee"},
    "genecis": {
        "focus_attribute": "FA",
        "change_attribute": "CA",
        "focus_object": "FO",
        "change_object": "CO",
    },
}
METHOD = "Phương pháp"
META = ["ID", METHOD, "Cấu hình", "Chế độ", "Tập con", "Bảng"]
ERROR = "Lỗi"


def pivot(main, cfg):
    dataset = cfg["dataset"]
    if main.empty or set(main.dataset) != {dataset} or set(main["mode"]) != {cfg["mode"]}:
        raise ValueError("Dataset/mode mismatch or empty table_main")
    frame = main.set_index(["method", "group"], verify_integrity=True)
    methods = pd.Index(main.method.unique(), name="method")
    groups = GROUPS.get(dataset, {"all": ""})
    unknown = set(main.group) - set(groups) - ({"macro"} if dataset in ("fashioniq", "genecis") else set())
    if unknown:
        raise ValueError(f"Unknown groups: {unknown}")

    def series(group, col):
        keys = pd.MultiIndex.from_product([methods, [group]])
        return pd.to_numeric(frame[col].reindex(keys)).reset_index(drop=True)

    scores = {}
    for group, prefix in groups.items():
        for metric in _METRICS[dataset]:
            key = prefix + metric[1:] if prefix else metric.replace("subset", "Sub")
            value = series(group, metric)
            if (value.notna() & ~value.between(0, 1)).any():
                raise ValueError(f"Invalid score: {key}")
            scores[key] = value * 100
    result = pd.DataFrame(scores)
    if dataset in GROUPS:
        for metric in _METRICS[dataset]:
            tail = metric[1:]
            avg = result[[p + tail for p in groups.values()]].mean(axis=1, skipna=False)
            if dataset == "fashioniq":
                result["Avg" + tail + " gốc"] = series("macro", metric) * 100
                result["Tính lại " + tail] = avg.round(2)
                result["Lệch " + tail] = (result["Avg" + tail + " gốc"] - avg.round(2)).round(2)
            else:
                result["Avg" + tail] = avg
        if dataset == "fashioniq":
            result = result[
                list(scores)
                + [
                    f"{p}@{k}{s}"
                    for p, s in [("Avg", " gốc"), ("Tính lại ", ""), ("Lệch ", "")]
                    for k in (10, 50)
                ]
            ]
    elif dataset == "cirr":
        result["Avg"] = (result["R@5"] + result["Sub@1"]) / 2
    result[ERROR] = pd.concat([series(g, "errors") for g in groups], axis=1).sum(
        axis=1, min_count=len(groups)
    )
    meta = pd.DataFrame(
        {
            "ID": [f"L{i:02}" for i in range(1, len(methods) + 1)],
            METHOD: methods,
            "Cấu hình": cfg.get("version", "ZSCIR"),
            "Chế độ": "Zero-shot",
            "Tập con": " · ".join(dict.fromkeys([cfg["split"], cfg["mode"]])),
            "Bảng": "table_main",
        }
    )
    return pd.concat([meta, result], axis=1)


def read_run(archive, reference=None):
    with zipfile.ZipFile(archive) as z:

        def read(path):
            with z.open(path) as f:
                return pd.read_csv(f, encoding="utf-8-sig")

        cfg = json.loads(z.read("lock/config.json"))
        summary = json.loads(z.read("report/summary.json"))
        name = NAMES[cfg["dataset"]]
        main = read("report/tables/table_main.csv")
        wide = pivot(main, cfg)
        info = {k: cfg.get(k) for k in ("dataset", "mode", "split", "seed", "version", "code")}
        info.update(
            model=cfg.get("model", {}).get("vlm_model"),
            queries=summary.get("n"),
            archive=Path(archive).name,
        )
        info.update({f"n · {g}": v for g, v in main.groupby("group").n.first().items()})
        tables = {"Overview": pd.DataFrame(info.items(), columns=["Thông tin", "Giá trị"]), name: wide}
        comp = main[
            ["method", "group", "metric", "n", "delta_vs_P", "ci_low", "ci_high", "errors"]
        ].copy()
        for col in ("delta_vs_P", "ci_low", "ci_high"):
            comp[col] *= 100
        tables["Comparison_pp"] = comp
        tables["Hypotheses"] = pd.DataFrame(
            [(k, summary.get(k, "not_tested")) for k in ("H1", "H2", "H3")],
            columns=["Hypothesis", "Status"],
        )
        for path in sorted(z.namelist()):
            if path.endswith(".csv") and path.startswith(("posthoc/", "report/tables/")):
                key = Path(path).stem.removeprefix("table_")
                try:
                    tables[key] = read(path)
                except pd.errors.EmptyDataError:
                    tables[key] = pd.DataFrame()
        if "errors" in tables and len(tables["errors"]):
            errors = tables["errors"]
            counts = errors.reason.value_counts().to_dict()
            counts["D = 0 (có thể trùng)"] = int(errors.D.eq(0).sum())
            if "replay/candidates.jsonl" in z.namelist():
                with z.open("replay/candidates.jsonl") as stream:
                    counts["initial (có thể trùng)"] = sum(
                        json.loads(line).get("error") == "initial" for line in stream
                    )
            tables["ErrorAnalysis"] = pd.DataFrame(
                [(k, v, 100 * v / len(errors)) for k, v in counts.items()],
                columns=["Loại", "Số lượng", "Tỷ lệ (%)"],
            )
        if "cost" in tables:
            time = tables["cost"]
            info["GPU"] = ", ".join(time.gpu.dropna().unique()) or "—"
            info["Live"] = f"{time.source.eq('live').sum()}/{len(time)}"
            tables["Overview"] = pd.DataFrame(info.items(), columns=["Thông tin", "Giá trị"])
    if reference:
        for sheet in (name, "Nguon"):
            ref = (
                pd.read_excel(reference, sheet_name=sheet, header=5, engine="openpyxl")
                .dropna(how="all")
                .dropna(axis=1, how="all")
            )
            tables["Reference" if sheet == name else "Sources"] = ref
    return name, tables
