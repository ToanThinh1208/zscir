import io
import unittest

import pandas as pd
from openpyxl import load_workbook

from zscir.presentation.benchmark import GROUPS, NAMES, pivot
from zscir.presentation.dashboard import benchmark_html, charts, excel
from zscir.reports import _METRICS


def fixture(key):
    cfg = dict(dataset=key, mode="full", split="val")
    data = []
    groups = list(GROUPS.get(key, {"all": ""}))
    if key == "fashioniq":
        groups.append("macro")
    for group in groups:
        for method in ["P", "B4"]:
            data.append(
                dict(
                    dataset=key,
                    mode="full",
                    method=method,
                    group=group,
                    errors=1,
                    **{metric: 0.5 for metric in _METRICS[key]},
                )
            )
    return pd.DataFrame(data), cfg


class DashboardTest(unittest.TestCase):
    def test_workbook(self):
        sheets = {NAMES[k]: pivot(*fixture(k)) for k in NAMES}
        file = excel(sheets)
        book = load_workbook(io.BytesIO(file), data_only=True)
        self.assertEqual(book["FashionIQ"]["Q7"].value, 0)
        self.assertEqual(book["FashionIQ"]["S7"].value, 3)
        self.assertEqual(book["CIRR"]["N7"].value, 50)
        self.assertEqual(book["CIRCO"]["J7"].value, 50)
        self.assertEqual(book["GeneCIS"]["U7"].value, 50)
        self.assertEqual(book["GeneCIS"]["U6"].value, "Avg@3")
        self.assertIn("AVERAGE", load_workbook(io.BytesIO(file))["GeneCIS"]["U7"].value)

    def test_missing(self):
        df, cfg = fixture("genecis")
        wide = pivot(df.iloc[:-2], cfg)
        self.assertTrue(wide["Avg@1"].isna().all())
        self.assertIn("—", benchmark_html(wide))

    def test_invalid(self):
        df, cfg = fixture("cirr")
        with self.assertRaises(ValueError):
            pivot(pd.concat([df, df]), cfg)
        df.loc[0, "R@1"] = 20
        with self.assertRaises(ValueError):
            pivot(df, cfg)

    def test_charts(self):
        for key, name in NAMES.items():
            wide = pivot(*fixture(key))
            tables = {
                name: wide,
                "cost": pd.DataFrame(
                    dict(method=["P", "B4"], seconds=[2.0, 1.0], source=["live", "live"])
                ),
            }
            plots = charts(name, tables)
            for label in ("heatmap", "pareto", "performance_1"):
                self.assertTrue(plots[label].startswith(b"\x89PNG"))

    def test_mismatch(self):
        df, cfg = fixture("fashioniq")
        df.loc[df.group == "macro", "R@10"] = 0.6
        wide = pivot(df, cfg)
        self.assertEqual(wide["Lệch @10"].iloc[0], 10)
        self.assertIn("#FFE196", benchmark_html(wide))
