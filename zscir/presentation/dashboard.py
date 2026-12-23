"""Offline dashboard and Excel/LaTeX exports for ZSCIR results.zip."""

import shutil
import zipfile
from html import escape
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .benchmark import ERROR, META, METHOD, NAMES, read_run

NAVY = "#143858"
TEAL = "#00796B"
NOTES = {
    "CIRR": "Avg = (R@5 + Sub@1) / 2",
    "CIRCO": "mAP theo nhiều ảnh đích",
    "FashionIQ": "Trung bình ba nhóm. Lệch = macro gốc − tính lại. Màu vàng khi |lệch| > 0,03 điểm.",
    "GeneCIS": "FA / CA / FO / CO = Focus Attribute / Change Attribute / Focus Object / Change Object. Avg tính đều bốn nhóm.",
    "Reference": "Số liệu tham khảo riêng theo nguồn, tập con và điều kiện huấn luyện.",
    "Comparison_pp": "Phương pháp trừ P, theo điểm phần trăm. CI 95%.",
    "cost": "Thời gian tính theo giây. Chỉ các dòng live có số đo GPU.",
    "main": "Bảng gốc theo thang 0–1.",
}


def metrics(df):
    return [c for c in df if c not in META + [ERROR] and not c.startswith(("Lệch", "Tính lại"))]


def flags(df):
    ranks = df[metrics(df)].rank(method="dense", ascending=False)
    for i, row in df.iterrows():
        for col, v in row.items():
            bg = "#DAF4EE" if row[METHOD] == "P" else ("#EDF4F8" if i % 2 else "#FFFFFF")
            rank = ranks.at[i, col] if col in ranks else None
            if rank == 1:
                bg = "#BDEAD6"
            if col.startswith("Lệch") and abs(v) > 0.03:
                bg = "#FFE196"
            if col == ERROR and v > 0:
                bg = "#FFD6D2"
            yield i, col, v, bg, rank == 1 or (col == METHOD and v == "P"), rank == 2


def excel(sheets):
    stream = BytesIO()
    with pd.ExcelWriter(
        stream,
        engine="xlsxwriter",
        engine_kwargs={"options": {"strings_to_formulas": False, "strings_to_urls": False}},
    ) as writer:
        book = writer.book
        heading = book.add_format(
            {"bold": True, "font_color": "white", "bg_color": NAVY, "valign": "vcenter"}
        )
        note = book.add_format(
            {"font_color": NAVY, "bg_color": "#EAF4F7", "text_wrap": True, "valign": "vcenter"}
        )
        styles = {}
        for name, df in sheets.items():
            if df.empty:
                continue
            df.to_excel(writer, sheet_name=name, startrow=6, index=False, header=False, na_rep="—")
            ws = writer.sheets[name]
            wide = name in NAMES.values()
            ws.hide_gridlines(2)
            ws.freeze_panes(6, 2 if wide else 1)
            last = max(1, len(df.columns) - 1)
            ws.merge_range(1, 0, 1, last, "ZSCIR    /    " + name, heading)
            ws.set_row(1, 25)
            ws.merge_range(3, 0, 3, last, NOTES.get(name, "Nguồn · Kết quả ZSCIR"), note)
            ws.set_row(3, 32)
            ws.write_row(5, 0, list(df.columns), heading)
            ws.set_row(5, 23)
            ws.autofilter(5, 0, len(df) + 5, len(df.columns) - 1)
            for j, c in enumerate(df):
                width = max(len(str(c)) + 6, min(52, df[c].astype(str).str.len().max() + 3))
                ws.set_column(j, j, max(15, width))
            if not wide:
                continue
            for i, c, v, bg, bold, under in flags(df):
                j = df.columns.get_loc(c)
                key = bg, bold, under, c in META + [ERROR]
                if key not in styles:
                    styles[key] = book.add_format(
                        {
                            "bg_color": bg,
                            "font_color": NAVY,
                            "bold": bool(bold),
                            "underline": int(under),
                            "num_format": "General" if key[-1] else "0.00",
                        }
                    )
                style = styles[key]
                row = i + 7
                if pd.isna(v):
                    ws.write(i + 6, j, "—", style)
                    continue
                exp = None
                if name == "FashionIQ":
                    expr = {
                        14: "AVERAGE(G#,I#,K#)",
                        15: "AVERAGE(H#,J#,L#)",
                        16: "M#-O#",
                        17: "N#-P#",
                    }.get(j)
                    if expr:
                        exp = "=ROUND(" + expr.replace("#", str(row)) + ",2)"
                elif name == "CIRR" and c == "Avg":
                    exp = f"=AVERAGE(H{row},K{row})"
                elif name == "GeneCIS" and c.startswith("Avg"):
                    cols = ["GJMP", "HKNQ", "ILOR"][int(c[-1]) - 1]
                    exp = "=AVERAGE(" + ",".join(x + str(row) for x in cols) + ")"
                if exp:
                    ws.write_formula(i + 6, j, exp, style, float(v))
                else:
                    ws.write(i + 6, j, v, style)
    return stream.getvalue()


def charts(name, tables):
    wide = tables[name].set_index(METHOD)
    scores = wide[metrics(tables[name])]
    result = {}

    def save(fig, key):
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=125, bbox_inches="tight")
        result[key] = buf.getvalue()

    fig = Figure(
        figsize=(max(9, len(scores.columns) * 1.04), len(scores) * 0.36 + 2), layout="constrained"
    )
    ax = fig.subplots()
    ax.imshow(scores, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(scores.columns)), scores.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(scores)), scores.index)
    ax.set_title(f"{name}  /  {wide['Tập con'].iloc[0]}  ·  %")
    for (i, j), v in np.ndenumerate(scores.to_numpy()):
        ax.text(
            j,
            i,
            "—" if pd.isna(v) else f"{v:.2f}",
            ha="center",
            va="center",
            color="white" if v >= 55 else NAVY,
            fontsize=8,
        )
    save(fig, "heatmap")
    if name in ("FashionIQ", "GeneCIS"):
        groups = [
            [k for k in scores if k.endswith("@" + str(n)) and not k.startswith("Avg")]
            for n in ((10, 50) if name == "FashionIQ" else (1, 2, 3))
        ]
        groups.append([k for k in scores if k.startswith("Avg")])
    elif name == "CIRR":
        groups = [[c for c in scores if c.startswith(prefix)] for prefix in ("R@", "Sub@")]
    else:
        groups = [list(scores)]
    for idx, cols in enumerate(groups):
        fig = Figure(figsize=(11, 4.6), layout="constrained")
        ax = fig.subplots()
        for j, c in enumerate(cols):
            ax.bar(
                np.arange(len(scores)) + (j - (len(cols) - 1) / 2) * 0.84 / len(cols),
                scores[c],
                0.84 / len(cols),
                label=c,
                color=[NAVY, TEAL, "#E7A447", "#8465AB"][j],
            )
        ax.set_xticks(range(len(scores)), scores.index, rotation=45, ha="right")
        ax.set_ylim(0, 104)
        ax.set_ylabel("mAP (%)" if name == "CIRCO" else "Recall (%)")
        ax.legend(ncol=len(cols), loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
        save(fig, f"performance_{idx + 1}")
    primary = {"FashionIQ": "Avg@10 gốc", "GeneCIS": "Avg@1", "CIRR": "R@1", "CIRCO": "mAP@5"}[name]
    if "B4" in scores.index:
        diff = scores[primary] - scores.at["B4", primary]
        fig = Figure(figsize=(10, 4), layout="constrained")
        ax = fig.subplots()
        ax.bar(diff.index, diff, color=[TEAL if v >= 0 else "#BD5445" for v in diff])
        ax.tick_params(axis="x", rotation=45)
        ax.set_ylabel(f"Δ {primary} vs B4 (pp)")
        ax.axhline(0, color=NAVY, lw=0.8)
        save(fig, "vs_B4")
    if "ErrorAnalysis" in tables:
        err = tables["ErrorAnalysis"]
        fig = Figure(figsize=(8, 3.5), layout="constrained")
        ax = fig.subplots()
        ax.barh(err.iloc[:, 0], err.iloc[:, 2], color=TEAL)
        ax.set_xlabel("Tỷ lệ truy vấn (%)")
        ax.set_xlim(0, 100)
        save(fig, "diagnostics")
    if "cost" in tables:
        cost = tables["cost"]
        live = (
            cost[(cost.source == "live") & (cost.seconds > 0)]
            .set_index("method")
            .join(scores[[primary]])
            .dropna(subset=[primary])
            .sort_values("seconds")
        )
        if not live.empty:
            fig = Figure(figsize=(9, 5), layout="constrained")
            ax = fig.subplots()
            front = live.groupby("seconds")[primary].max()
            front = front[front > front.cummax().shift(fill_value=-1)]
            ax.plot(front.index, front.values, color=TEAL, marker="o", label="Pareto")
            ax.scatter(live.seconds, live[primary], color=NAVY)
            for j, (m, row) in enumerate(live.iterrows()):
                ax.annotate(
                    m,
                    (row.seconds, row[primary]),
                    xytext=(4, 5 + 10 * (j % 3)),
                    textcoords="offset points",
                )
            ax.set(xlabel="Giây / truy vấn", ylabel=primary + " (%)")
            ax.legend()
            save(fig, "pareto")
    return result


def benchmark_html(df):
    rows = []
    for i, c, v, bg, bold, under in flags(df):
        if c == "ID":
            rows.append([])
        text = "—" if pd.isna(v) else str(v) if c in META + [ERROR] else f"{v:.2f}"
        css = f"color:{NAVY};background:{bg};padding:6px 10px;"
        if bold:
            css += "font-weight:bold;"
        if under:
            css += "text-decoration:underline;"
        if c == METHOD:
            css += "position:sticky;left:0;"
        rows[-1].append(f'<td style="{css}">{escape(text)}</td>')
    heads = "".join(
        f'<th style="background:{NAVY};color:white;padding:8px">{escape(c)}</th>' for c in df
    )
    return (
        '<div style="overflow:auto;max-height:600px"><table style="white-space:nowrap"><thead style="position:sticky;top:0;z-index:2"><tr>'
        + heads
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


def display_report(name, tables, pictures):
    from IPython.display import HTML, Image, display

    def heading(s):
        display(HTML(f"<h3>{escape(s)}</h3><p>{escape(NOTES.get(s, ''))}</p>"))

    heading("Overview")
    display(tables["Overview"])
    heading(name)
    display(HTML(benchmark_html(tables[name])))
    if "cost" in tables and "pareto" not in pictures:
        print("Chưa có phép đo GPU trực tiếp hợp lệ cho biểu đồ Pareto.")
    for k, v in pictures.items():
        heading(k)
        display(Image(data=v, format="png", width=980))
    for k in ["Comparison_pp", "ablation", "cost", "ErrorAnalysis", "Hypotheses", "Reference"]:
        if k in tables and not tables[k].empty:
            heading(k)
            display(
                HTML(
                    '<div style="overflow:auto;max-height:400px">'
                    + tables[k]
                    .head(200)
                    .to_html(index=False, na_rep="—", float_format=lambda v: f"{v:.5g}")
                    + "</div>"
                )
            )
    for k in ("main", "errors", "h1", "h2", "author", "published", "gate", "subgroups", "Sources"):
        if k in tables and not tables[k].empty:
            display(
                HTML(
                    f'<details><summary>{k} · {len(tables[k])} dòng (tối đa 200 dòng xem trước)</summary><div style="overflow:auto;max-height:400px">'
                    + tables[k].head(200).to_html(index=False, na_rep="—")
                    + "</div></details>"
                )
            )


def latex(df):
    special = {x: "\\" + x for x in "#$%&_{}"}
    special.update({"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"})

    def line(values):
        return " & ".join("".join(special.get(x, x) for x in str(v)) for v in values) + r" \\"

    return "\n".join(
        [
            r"\begin{tabular}{" + "l" + "r" * (len(df.columns) - 1) + "}",
            line(df.columns),
            r"\hline",
            *[line(row) for row in df.round(4).fillna("—").values],
            r"\end{tabular}",
        ]
    )


def export(archive, output=".", reference=None, show=False):
    """Create an enriched copy. Keep original predictions, reports and logs intact."""
    archive = Path(archive)
    name, tables = read_run(archive, reference)
    pictures = charts(name, tables)
    workbook = excel(tables)
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    base = archive.stem + "_benchmark"
    final = dest / (base + ".zip")
    xlsx = dest / (base + ".xlsx")
    with TemporaryDirectory(dir=dest) as tmp:
        temp = Path(tmp) / "result.zip"
        shutil.copyfile(archive, temp)
        with zipfile.ZipFile(temp, "a", compression=zipfile.ZIP_DEFLATED) as z:
            if any(p.startswith("benchmark/") for p in z.namelist()):
                raise ValueError("Chọn ZIP kết quả gốc để tạo lại báo cáo.")
            z.writestr(f"benchmark/Benchmark_{name}.xlsx", workbook)
            for k, df in tables.items():
                if df.empty or k in ("Sources", "Reference"):
                    continue
                if k in (name, "Comparison_pp", "ErrorAnalysis", "Hypotheses"):
                    z.writestr(f"benchmark/tables/{k}.csv", df.to_csv(index=False).encode("utf-8-sig"))
                if k in (name, "ablation", "cost"):
                    view = df[[METHOD] + metrics(df)].round(2) if k == name else df
                    z.writestr(f"benchmark/latex/{k}.tex", latex(view))
            for key, png in pictures.items():
                z.writestr(f"benchmark/figures/{key}.png", png)
            for path in z.namelist():
                if path.startswith("report/figures/") and path.endswith(".png"):
                    pictures[Path(path).stem] = z.read(path)
        with zipfile.ZipFile(temp) as z:
            if z.testzip():
                raise IOError("ZIP CRC failure")
        temp.replace(final)
        (Path(tmp) / "book.xlsx").write_bytes(workbook)
        (Path(tmp) / "book.xlsx").replace(xlsx)
    if show:
        import os

        from IPython.display import FileLink, display

        for f in (xlsx, final):
            print(f.resolve())
            display(FileLink(os.path.relpath(f)))
        display_report(name, tables, pictures)
    return final, xlsx


def combine(archives, output):
    runs = {}
    for archive in archives:
        name, tables = read_run(archive)
        if name in runs:
            raise ValueError(f"Duplicate dataset: {name}")
        runs[name] = tables[name]
    if not runs:
        raise ValueError("No results")
    Path(output).write_bytes(excel(runs))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("archives", nargs="+")
    parser.add_argument("--out", type=Path, default=Path.cwd())
    parser.add_argument("--reference")
    args = parser.parse_args()
    for path in args.archives:
        print(export(path, args.out, args.reference))
    if len(args.archives) > 1:
        combine(args.archives, args.out / "Benchmark_ZSCIR_runs.xlsx")
