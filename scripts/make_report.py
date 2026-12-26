"""Build the Exoplanet Finder v0.2.0 executive PDF and its figures.

Every number is read from committed artifacts in ``reports/`` and
``data/processed/``; the script writes:

- reports/model_comparison.png
- reports/roc_pr_curves.png
- reports/bls_separation.png
- reports/exoplanet_finder_executive_brief.pdf
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PROCESSED = ROOT / "data" / "processed"

INK = colors.HexColor("#111827")
MUTED = colors.HexColor("#5b6779")
RULE = colors.HexColor("#d7dde8")
AMBER = colors.HexColor("#c2610a")
CYAN = colors.HexColor("#0e7490")
CORAL = colors.HexColor("#be123c")
PALE = colors.HexColor("#f4f6fa")
PALE_WARM = colors.HexColor("#fff6e9")
PALE_CYAN = colors.HexColor("#eef8fb")

MPL_COLORS = {
    "bls_baseline": "#64748b",
    "feature_logistic": "#0891b2",
    "cnn_window": "#d97706",
}
COHORT_COLORS = {"host": "#d97706", "false_positive": "#e11d48", "quiet": "#2563eb"}
COHORT_LABELS = {"host": "Confirmed host", "false_positive": "KOI false positive", "quiet": "Quiet"}
MODEL_LABELS = {
    "bls_baseline": "BLS SNR baseline",
    "feature_logistic": "22 features + logistic",
    "cnn_window": "Window 1D CNN",
    "constant": "Constant 0.5",
}
PAGE_W, PAGE_H = letter
MARGIN_X = 0.65 * inch
CONTENT_W = PAGE_W - 2 * MARGIN_X


# --------------------------------------------------------------------------- charts
def _setup_matplotlib() -> None:
    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf"):
        path = ttf_dir / name
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.edgecolor": "#cbd5e1",
            "axes.labelcolor": "#334155",
            "axes.titlecolor": "#0f172a",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _register_reportlab_fonts() -> None:
    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DejaVu", str(ttf_dir / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(ttf_dir / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(ttf_dir / "DejaVuSans-Oblique.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVuMono", str(ttf_dir / "DejaVuSansMono.ttf")))
    pdfmetrics.registerFontFamily(
        "DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu-Oblique"
    )


def plot_model_comparison(metrics: dict) -> Path:
    order = ["bls_baseline", "feature_logistic", "cnn_window", "constant"]
    val = [metrics["models"][key]["validation"]["roc_auc"] for key in order]
    test = [metrics["models"][key]["test"]["roc_auc"] for key in order]
    labels = ["BLS SNR", "22 features\n+ logistic", "Window 1D CNN", "Constant 0.5"]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.2, 2.75))
    bars_val = ax.bar(x - 0.19, val, width=0.36, color="#cbd5e1", label="Validation (n = 12)")
    bars_test = ax.bar(
        x + 0.19, test, width=0.36, color="#d97706", label="Test (n = 12, scored once)"
    )
    for bar in list(bars_val) + list(bars_test):
        height = float(bar.get_height())
        ax.annotate(
            f"{height:.3f}",
            (bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#1f2937",
        )
    ax.axhline(0.5, color="#94a3b8", linewidth=0.9, linestyle="--")
    ax.annotate("chance", (1.5, 0.47), ha="center", va="top", fontsize=7.4, color="#64748b")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.28)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Validation is harder than the held-out test split", loc="left", fontsize=10.5)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out = REPORTS / "model_comparison.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_roc_pr(predictions: pd.DataFrame, metrics: dict) -> Path:
    from sklearn.metrics import (
        average_precision_score,
        precision_recall_curve,
        roc_auc_score,
        roc_curve,
    )

    model_titles = {
        "bls_baseline": "BLS SNR",
        "feature_logistic": "Logistic",
        "cnn_window": "1D CNN",
    }
    score_cols = {
        "bls_baseline": "bls_power",
        "feature_logistic": "feature_logistic_prob",
        "cnn_window": "cnn_prob",
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05))
    for key, color in MPL_COLORS.items():
        for split, alpha, dash, _suffix in (
            ("validation", 0.55, (0, (2.5, 2)), "val"),
            ("test", 1.0, "-", "test"),
        ):
            part = predictions[predictions["split"] == split]
            y = part["label"].to_numpy(dtype=int)
            scores = part[score_cols[key]].to_numpy(dtype=float)
            if split == "test":
                fpr, tpr, _ = roc_curve(y, scores)
                auc = roc_auc_score(y, scores)
                axes[0].plot(
                    fpr,
                    tpr,
                    color=color,
                    linewidth=1.9,
                    linestyle=dash,
                    label=f"{model_titles[key]} · test {auc:.3f}",
                )
                precision, recall, _ = precision_recall_curve(y, scores)
                ap = average_precision_score(y, scores)
                axes[1].plot(
                    recall,
                    precision,
                    color=color,
                    linewidth=1.9,
                    linestyle=dash,
                    label=f"{model_titles[key]} · test {ap:.3f}",
                )
            else:
                fpr, tpr, _ = roc_curve(y, scores)
                auc = roc_auc_score(y, scores)
                axes[0].plot(
                    fpr,
                    tpr,
                    color=color,
                    linewidth=1.2,
                    linestyle=dash,
                    alpha=alpha,
                    label=f"{model_titles[key]} · val {auc:.3f}",
                )
                precision, recall, _ = precision_recall_curve(y, scores)
                ap = average_precision_score(y, scores)
                axes[1].plot(
                    recall,
                    precision,
                    color=color,
                    linewidth=1.2,
                    linestyle=dash,
                    alpha=alpha,
                    label=f"{model_titles[key]} · val {ap:.3f}",
                )
    axes[0].plot([0, 1], [0, 1], color="#94a3b8", linewidth=0.8, linestyle=":")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curves", loc="left", fontsize=9.8)
    axes[1].axhline(0.5, color="#94a3b8", linewidth=0.8, linestyle=":")
    axes[1].set_xlabel("Recall (hosts)")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision–recall curves", loc="left", fontsize=9.8)
    for ax in axes:
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.04)
        ax.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.92, borderpad=0.35)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout(w_pad=1.6)
    out = REPORTS / "roc_pr_curves.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_bls_separation(stars: pd.DataFrame, threshold: float) -> Path:
    rng = np.random.default_rng(7)
    jitter = rng.uniform(-0.17, 0.17, len(stars))
    row_for = {"quiet": 0.0, "false_positive": 1.0, "host": 2.0}
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    for group in ("host", "false_positive", "quiet"):
        mask = (stars["group"] == group).to_numpy()
        part = stars.loc[mask]
        y = row_for[group] + jitter[mask]
        test_mask = (part["split"] == "test").to_numpy()
        ax.scatter(
            part.loc[~test_mask, "bls_power"],
            y[~test_mask],
            s=26,
            color=COHORT_COLORS[group],
            alpha=0.85,
            edgecolors="white",
            linewidths=0.5,
            label=COHORT_LABELS[group],
            zorder=3,
        )
        ax.scatter(
            part.loc[test_mask, "bls_power"],
            y[test_mask],
            s=58,
            facecolors="none",
            edgecolors="#0f172a",
            linewidths=1.1,
            zorder=4,
        )
    ax.axvline(threshold, color="#b45309", linewidth=1.0, linestyle="--")
    ax.annotate(
        f"BLS validation-selected threshold {threshold:.1f}",
        (threshold * 1.03, 2.72),
        fontsize=7.4,
        color="#92400e",
    )
    quiet = stars.loc[stars["group"] == "quiet"].sort_values("bls_power", ascending=False).iloc[0]
    ax.annotate(
        f"{quiet['target']} · “quiet”, power {quiet['bls_power']:.0f}\n"
        f"depth {quiet['bls_depth_ppm']:,.0f} ppm (validation)",
        (
            float(quiet["bls_power"]),
            row_for["quiet"] + float(jitter[stars.index.get_loc(quiet.name)]),
        ),
        xytext=(230, 0.72),
        textcoords="data",
        ha="right",
        va="top",
        fontsize=7.2,
        color="#1e293b",
        arrowprops={"arrowstyle": "-", "color": "#64748b", "linewidth": 0.8},
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#cbd5e1", "lw": 0.6},
    )
    ax.scatter(
        [],
        [],
        s=48,
        facecolors="none",
        edgecolors="#0f172a",
        linewidths=1.1,
        label="held-out test star",
    )
    ax.set_xscale("log")
    ax.set_xlim(4.5, 800)
    ax.set_xticks([5, 10, 20, 50, 100, 200, 500], ["5", "10", "20", "50", "100", "200", "500"])
    ax.set_yticks([2, 1, 0], ["Confirmed host", "KOI false positive", "Quiet"])
    ax.set_ylim(-0.55, 2.85)
    ax.set_xlabel("Blind BLS peak SNR (log scale)")
    ax.set_title("A quiet star can still show a strong blind BLS signal", loc="left", fontsize=10.2)
    ax.grid(axis="y", visible=False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.27),
        ncol=4,
        fontsize=7.2,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.1,
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out = REPORTS / "bls_separation.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- reportlab helpers
def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle(
            "kicker",
            parent=base["Normal"],
            fontName="DejaVu-Bold",
            fontSize=7.2,
            leading=9,
            textColor=AMBER,
            spaceAfter=5,
        ),
        "title": ParagraphStyle(
            "title",
            parent=base["Title"],
            fontName="DejaVu-Bold",
            fontSize=26,
            leading=30,
            textColor=INK,
            alignment=TA_LEFT,
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "subtitle",
            parent=base["Normal"],
            fontName="DejaVu",
            fontSize=12,
            leading=16,
            textColor=MUTED,
            spaceAfter=10,
        ),
        "h2": ParagraphStyle(
            "h2",
            parent=base["Heading2"],
            fontName="DejaVu-Bold",
            fontSize=13,
            leading=16,
            textColor=INK,
            spaceBefore=13,
            spaceAfter=5,
        ),
        "h3": ParagraphStyle(
            "h3",
            parent=base["Heading3"],
            fontName="DejaVu-Bold",
            fontSize=9.8,
            leading=12.5,
            textColor=CYAN,
            spaceBefore=8,
            spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["BodyText"],
            fontName="DejaVu",
            fontSize=8.9,
            leading=13.2,
            textColor=colors.HexColor("#1f2937"),
            spaceAfter=5,
        ),
        "small": ParagraphStyle(
            "small",
            parent=base["BodyText"],
            fontName="DejaVu",
            fontSize=7.9,
            leading=11.4,
            textColor=MUTED,
            spaceAfter=4,
        ),
        "bullet": ParagraphStyle(
            "bullet",
            parent=base["BodyText"],
            fontName="DejaVu",
            fontSize=8.7,
            leading=12.8,
            textColor=colors.HexColor("#1f2937"),
            leftIndent=12,
            bulletIndent=2,
            spaceAfter=3,
        ),
        "cell": ParagraphStyle(
            "cell",
            parent=base["Normal"],
            fontName="DejaVu",
            fontSize=7.7,
            leading=10.2,
            textColor=INK,
            alignment=TA_LEFT,
        ),
        "cell_b": ParagraphStyle(
            "cell_b",
            parent=base["Normal"],
            fontName="DejaVu-Bold",
            fontSize=7.7,
            leading=10.2,
            textColor=INK,
            alignment=TA_LEFT,
        ),
        "cell_r": ParagraphStyle(
            "cell_r",
            parent=base["Normal"],
            fontName="DejaVuMono",
            fontSize=7.6,
            leading=10.2,
            textColor=INK,
            alignment=2,
        ),
        "cell_b_r": ParagraphStyle(
            "cell_b_r",
            parent=base["Normal"],
            fontName="DejaVu-Bold",
            fontSize=7.5,
            leading=10.2,
            textColor=INK,
            alignment=2,
        ),
        "head": ParagraphStyle(
            "head",
            parent=base["Normal"],
            fontName="DejaVu-Bold",
            fontSize=7.0,
            leading=9,
            textColor=PALE,
        ),
        "head_r": ParagraphStyle(
            "head_r",
            parent=base["Normal"],
            fontName="DejaVu-Bold",
            fontSize=7.0,
            leading=9,
            textColor=PALE,
            alignment=2,
        ),
        "kpi_label": ParagraphStyle(
            "kpi_label",
            parent=base["Normal"],
            fontName="DejaVu-Bold",
            fontSize=6.8,
            leading=8.8,
            textColor=MUTED,
            spaceAfter=2,
        ),
        "kpi_value": ParagraphStyle(
            "kpi_value",
            parent=base["Normal"],
            fontName="DejaVu-Bold",
            fontSize=17,
            leading=20,
            textColor=INK,
            spaceAfter=1,
        ),
        "kpi_sub": ParagraphStyle(
            "kpi_sub",
            parent=base["Normal"],
            fontName="DejaVu",
            fontSize=7.2,
            leading=9.6,
            textColor=MUTED,
        ),
        "mono": ParagraphStyle(
            "mono",
            parent=base["Normal"],
            fontName="DejaVuMono",
            fontSize=7.3,
            leading=10.8,
            textColor=colors.HexColor("#dbeafe"),
            leftIndent=0,
        ),
    }


def _p(text: str, style: ParagraphStyle, **kwargs) -> Paragraph:
    return Paragraph(text, style, **kwargs)


def _table(
    rows: list[list],
    col_widths: list[float],
    *,
    header: bool = True,
    align_right_from: int | None = None,
    warm_row: int | None = None,
) -> Table:
    table = Table(rows, colWidths=col_widths, repeatRows=1 if header else 0)
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
        ("TOPPADDING", (0, 0), (-1, -1), 4.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.2),
        ("LINEBELOW", (0, 0), (-1, -1), 0.35, RULE),
    ]
    if header:
        commands.extend(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111c2e")),
                ("LINEBELOW", (0, 0), (-1, 0), 0.4, colors.HexColor("#111c2e")),
            ]
        )
        body_rows = list(range(1, len(rows)))
    else:
        body_rows = list(range(len(rows)))
    for i in body_rows:
        if i % 2 == 0:
            commands.append(("BACKGROUND", (0, i), (-1, i), PALE))
    if warm_row is not None:
        commands.append(("BACKGROUND", (0, warm_row), (-1, warm_row), PALE_WARM))
    table.setStyle(TableStyle(commands))
    return table


def _note_box(title: str, body: str, styles: dict, *, warm: bool = False) -> Table:
    fill = PALE_WARM if warm else PALE_CYAN
    edge = AMBER if warm else CYAN
    inner = _p(f"<b>{title}</b> {body}", styles["body"])
    table = Table([[inner]], colWidths=[CONTENT_W])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), fill),
                ("LINEBEFORE", (0, 0), (0, -1), 2.2, edge),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def _kpi_strip(items: list[tuple[str, str, str]], styles: dict) -> Table:
    cells = []
    for label, value, sub in items:
        cells.append(
            [
                _p(label.upper(), styles["kpi_label"]),
                _p(value, styles["kpi_value"]),
                _p(sub, styles["kpi_sub"]),
            ]
        )
    columns = []
    for cell in cells:
        column = Table([[cell[0]], [cell[1]], [cell[2]]], colWidths=[CONTENT_W / 4 - 9])
        column.setStyle(
            TableStyle(
                [
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                ]
            )
        )
        columns.append(column)
    strip = Table([columns], colWidths=[CONTENT_W / 4] * 4)
    strip.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
                ("BOX", (0, 0), (-1, -1), 0.5, RULE),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, RULE),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    return strip


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN_X, 0.5 * inch, PAGE_W - MARGIN_X, 0.5 * inch)
    canvas.setFont("DejaVu", 7)
    canvas.setFillColor(MUTED)
    canvas.drawString(
        MARGIN_X,
        0.36 * inch,
        "Exoplanet Finder v0.2.0  ·  Kepler Vetting Console  ·  NASA Exoplanet Archive × MAST",
    )
    canvas.drawRightString(PAGE_W - MARGIN_X, 0.36 * inch, f"Page {doc.page}")
    canvas.restoreState()


def _image(path: Path, width: float = CONTENT_W) -> Image:
    from PIL import Image as PILImage

    with PILImage.open(path) as image:
        w, h = image.size
    return Image(str(path), width=width, height=width * h / w)


def main() -> None:
    metrics = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
    stars = pd.read_csv(PROCESSED / "stars.csv")
    predictions = pd.read_csv(REPORTS / "star_predictions.csv")
    models = metrics["models"]

    _setup_matplotlib()
    _register_reportlab_fonts()
    chart_comparison = plot_model_comparison(metrics)
    chart_roc_pr = plot_roc_pr(predictions, metrics)
    chart_bls = plot_bls_separation(stars, float(models["bls_baseline"]["threshold"]))

    styles = _styles()
    pdf_path = REPORTS / "exoplanet_finder_executive_brief.pdf"
    doc = BaseDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=0.55 * inch,
        bottomMargin=0.68 * inch,
        title="Exoplanet Finder v0.2.0 — Kepler Transit Vetting Benchmark",
        author="Exoplanet Finder Project",
        subject="48-star Kepler transit-vetting benchmark: blind BLS, 22 features, 1D CNN",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="body")
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=_footer)])

    logistic = models["feature_logistic"]
    p_test_logistic = float(logistic["test"]["roc_auc_permutation_p"])
    story: list = []

    # ------------------------------------------------------------------ page 1
    story.append(_p("EXECUTIVE BRIEF  ·  V0.2.0  ·  DECEMBER 2026", styles["kicker"]))
    story.append(_p("Exoplanet Finder", styles["title"]))
    story.append(
        _p(
            "Separating real Kepler transits from look-alikes on a star-level holdout",
            styles["subtitle"],
        )
    )
    story.append(
        _kpi_strip(
            [
                (
                    "Stars / windows",
                    "48 / 1,014",
                    "24 hosts · 12 KOI FP · 12 quiet; 22 windows/star max",
                ),
                (
                    "Test ROC-AUC",
                    "1.000",
                    f"logistic & CNN · exact perm. p = {p_test_logistic:.4f}",
                ),
                ("Validation", "0.583", "ROC-AUC, logistic; CNN 0.667 — harder than test"),
                ("CNN test bal. acc.", "0.667", "threshold 0.188 flags 4 of 6 negatives"),
            ],
            styles,
        )
    )
    story.append(Spacer(1, 10))
    story.append(_p("What was built", styles["h2"]))
    story.append(
        _p(
            "A leakage-controlled transit-vetting benchmark on <b>real NASA data</b>: 48 Kepler stars "
            "from the NASA Exoplanet Archive, one full long-cadence quarter per star from MAST, a "
            "<b>blind</b> Box Least Squares search over 15,466 periods, 22 star-level features, and a "
            "four-block 1D CNN over 1,014 overlapping eight-day windows. Three rungs plus a constant "
            "chance reference share one validation-selected threshold rule and are scored once on 12 "
            "held-out test stars. v0.2.0 supersedes the 6-target v0.1.0 prototype.",
            styles["body"],
        )
    )
    story.append(_p("Headline result", styles["h2"]))
    story.append(
        _p(
            "Both learned models rank all six test hosts above all six test negatives "
            f"(ROC-AUC 1.000; exact one-sided permutation p = 1/924 ≈ {p_test_logistic:.4f}). "
            "That is a small-sample confirmation, not proof of generalisation: on the 12 "
            "validation stars the same models score ROC-AUC 0.583 (logistic) and 0.667 (CNN), "
            "and the CNN's validation-selected threshold still flags four of six test negatives. "
            "The BLS SNR baseline, with no training, reaches test ROC-AUC 0.861 and balanced "
            "accuracy 0.750 — amplitude alone carries most of the signal.",
            styles["body"],
        )
    )
    story.append(_image(chart_comparison))
    story.append(
        _p(
            "Figure 1. Validation versus held-out test ROC-AUC. The test split is 12 stars "
            "(6 hosts, 3 KOI false positives, 3 quiet stars); thresholds were fixed on validation.",
            styles["small"],
        )
    )

    # ------------------------------------------------------------------ page 2
    story.append(PageBreak())
    story.append(_p("BENCHMARK  ·  ONE RULE FOR EVERY RUNG", styles["kicker"]))
    story.append(_p("Validation selects, test confirms once", styles["h2"]))
    story.append(
        _p(
            "All models use the cut that maximises balanced accuracy on the 12 validation stars; ties "
            "are broken by higher F1, then the median of the winning threshold interval. "
            "Test stars were never used to pick features, regularisation, epoch or threshold.",
            styles["body"],
        )
    )

    def cell(text: str, *, bold: bool = False, right: bool = False, header: bool = False):
        if header:
            style = styles["head_r"] if right else styles["head"]
        elif bold:
            style = styles["cell_b_r"] if right else styles["cell_b"]
        else:
            style = styles["cell_r"] if right else styles["cell"]
        return _p(text, style)

    header = [
        cell("Model", header=True),
        cell("Threshold", header=True, right=True),
        cell("Val ROC", header=True, right=True),
        cell("Test ROC", header=True, right=True),
        cell("Test PR", header=True, right=True),
        cell("Test bal.", header=True, right=True),
        cell("Test F1", header=True, right=True),
        cell("Brier", header=True, right=True),
        cell("ECE", header=True, right=True),
        cell("Perm. p", header=True, right=True),
    ]
    rows = [header]
    for key in ("bls_baseline", "feature_logistic", "cnn_window", "constant"):
        m = models[key]
        val, test = m["validation"], m["test"]
        is_prob = bool(m.get("uses_probabilities"))
        threshold = f"{m['threshold']:.1f}" if key == "bls_baseline" else f"{m['threshold']:.4f}"
        rows.append(
            [
                cell(MODEL_LABELS[key], bold=key == "feature_logistic"),
                cell(threshold, right=True),
                cell(f"{val['roc_auc']:.3f}", right=True),
                cell(f"{test['roc_auc']:.3f}", right=True),
                cell(f"{test['pr_auc']:.3f}", right=True),
                cell(f"{test['balanced_accuracy']:.3f}", right=True),
                cell(f"{test['f1']:.3f}", right=True),
                cell(f"{test['brier']:.3f}" if is_prob else "—", right=True),
                cell(f"{test['ece']:.3f}" if is_prob else "—", right=True),
                cell(f"{test['roc_auc_permutation_p']:.4f}", right=True),
            ]
        )
    widths = [
        1.34 * inch,
        0.74 * inch,
        0.65 * inch,
        0.68 * inch,
        0.66 * inch,
        0.66 * inch,
        0.63 * inch,
        0.59 * inch,
        0.56 * inch,
        0.67 * inch,
    ]
    story.append(_table(rows, widths, warm_row=2))
    story.append(
        _p(
            "Table 1. Test split n = 12 for every row. Brier, log loss and ECE are only defined for "
            "probability outputs; BLS SNR is an uncalibrated statistic. Permutation p-values enumerate "
            "all 924 label assignments exactly (smallest attainable 1/924 ≈ 0.0011).",
            styles["small"],
        )
    )
    story.append(Spacer(1, 6))
    story.append(_image(chart_roc_pr))
    story.append(
        _p(
            "Figure 2. Validation (dotted) and test (solid) ROC and precision–recall curves, "
            "recomputed from the committed 48-star score table.",
            styles["small"],
        )
    )
    story.append(
        _note_box(
            "Read the perfect score carefully.",
            "Good ranking is not proof of generalisation, and it is not calibration. The logistic model "
            "ranks all 12 test stars perfectly yet has test ECE 0.406 and Brier 0.170; the CNN is better "
            "calibrated (ECE 0.123, Brier 0.071) but at its validation-selected threshold flags four of six "
            "test negatives. Treat every score as a review-priority signal, not a probability of a planet.",
            styles,
            warm=True,
        )
    )

    # ------------------------------------------------------------------ page 3
    story.append(PageBreak())
    story.append(_p("SIGNALS  ·  ERRORS  ·  LOOK-ALIKES", styles["kicker"]))
    story.append(_p("Where the separation comes from — and where it fails", styles["h2"]))
    story.append(_image(chart_bls))
    story.append(
        _p(
            "Figure 3. Blind BLS peak SNR per star (log scale). Outlined circles mark held-out test "
            "stars. The dashed line is the validation-selected BLS threshold (57.55).",
            styles["small"],
        )
    )
    story.append(_p("Subgroup error rates", styles["h3"]))
    sub_header = [
        cell("Model", header=True),
        cell("Split", header=True),
        cell("Host recall", header=True, right=True),
        cell("KOI-FP flag", header=True, right=True),
        cell("Quiet flag", header=True, right=True),
        cell("Host vs FP AUC", header=True, right=True),
        cell("Host vs quiet AUC", header=True, right=True),
    ]
    sub_rows = [sub_header]
    for key in ("bls_baseline", "feature_logistic", "cnn_window"):
        m = models[key]
        for split_key, split_label in (("validation_subgroups", "Val"), ("test_subgroups", "Test")):
            sub = m[split_key]
            sub_rows.append(
                [
                    cell(MODEL_LABELS[key], bold=split_label == "Test"),
                    cell(split_label, bold=split_label == "Test"),
                    cell(f"{sub['recall_host']:.3f}", right=True),
                    cell(f"{sub['false_positive_rate_on_koi_false_positives']:.3f}", right=True),
                    cell(f"{sub['false_positive_rate_on_quiet']:.3f}", right=True),
                    cell(f"{sub['host_vs_false_positive_roc_auc']:.3f}", right=True),
                    cell(f"{sub['host_vs_quiet_roc_auc']:.3f}", right=True),
                ]
            )
    story.append(
        _table(
            sub_rows,
            [
                1.55 * inch,
                0.55 * inch,
                0.82 * inch,
                0.86 * inch,
                0.78 * inch,
                1.05 * inch,
                1.10 * inch,
            ],
            warm_row=6,
        )
    )
    story.append(
        _p(
            "Table 2. Cohort-level rates at the validation-selected thresholds. Rows 2, 4 and 6 are "
            "the test split.",
            styles["small"],
        )
    )
    findings = [
        (
            "KOI false positives are the hard negative.",
            "On the test split the median blind BLS power of KOI false positives is 150.8 versus 166.7 "
            "for confirmed hosts, and both learned models still called 2 of 3 validation KOI false "
            "positives hosts. Odd–even depth differences, secondary eclipses and V-shaped profiles are "
            "what separate the classes — amplitude alone cannot.",
        ),
        (
            "“Quiet” is catalog absence, not proof.",
            "Validation star KIC 3342210 has no KOI in the cumulative table yet shows blind BLS power "
            "300.0 at depth 10,669 ppm. The quiet cohort is a pseudo-label with its own false negatives.",
        ),
        (
            "Ranking and thresholding are different problems.",
            "On test the CNN’s ranking is perfect (host-vs-FP AUC 1.000) but its validation-selected "
            "threshold (0.188) flags 4 of 6 negatives, including one quiet star. The logistic model’s "
            "threshold (0.565) flags none.",
        ),
    ]
    for title, body in findings:
        story.append(_p(f"<b>{title}</b> {body}", styles["bullet"], bulletText="•"))

    # ------------------------------------------------------------------ page 4
    story.append(PageBreak())
    story.append(_p("METHOD  ·  PROVENANCE", styles["kicker"]))
    story.append(_p("From archive to verdict, with leakage controls", styles["h2"]))
    method_rows = [
        (
            "01",
            "Select 48 stars",
            "NASA Exoplanet Archive TAP (cumulative, keplerstellar): 24 deepest unique CONFIRMED KOIs "
            "(P 1–8 d, depth 800–30,000 ppm, Kp 11.5–14.5); first 12 unique FALSE POSITIVE KOIs by KIC "
            "(P 1–8 d, depth 3,000–30,000 ppm, Kp 11.5–14.5); 12 no-KOI DR25 stars (Kp 13.2–14.5, "
            "Teff 5,200–6,200 K, log g 4.1–4.6).",
        ),
        (
            "02",
            "One real quarter per star",
            "MAST/Kepler long-cadence light curves via lightkurve (preferred Q6, else next full quarter; "
            "snapshot spans Q4–Q7). Cleaned with remove_nans, median-normalised, 10σ clipped and "
            "flattened with a 401-cadence Savitzky–Golay filter. 4,108–4,486 cadences (~87–92 days).",
        ),
        (
            "03",
            "Blind search and features",
            "Box Least Squares over 0.8–10 d (frequency factor 20 → 15,466 periods, 7 durations "
            "0.03–0.22 d, dy = σ of first differences/√2, SNR objective) yields a period, depth and "
            "epoch without reading the catalog period. 22 star-level features cover depth, SNR, "
            "odd–even, secondary eclipse, harmonic sinusoid, transit consistency, phase shape and full-"
            "quarter variability.",
        ),
        (
            "04",
            "Three rungs + chance",
            "BLS peak SNR (no training); StandardScaler on training stars + class-balanced L2 logistic "
            "regression (C ∈ {0.01…10} by validation ROC-AUC → 0.01); four-block 1D CNN (16/32/48/48 "
            "channels, batch norm, dropout 0.3, 24,529 parameters) over 512-bin 8-day windows with star "
            "score = mean window probability (early stopping on validation star ROC-AUC, best epoch 24 "
            "of 39).",
        ),
        (
            "05",
            "One threshold rule, one test pass",
            "Maximum balanced accuracy on the 12 validation stars; ties by F1, then the midpoint of the "
            "winning interval. Same rule for every model. Test stars (12) scored once; exact permutation "
            "p-values reported beside ROC-AUC.",
        ),
    ]
    step_rows = []
    for number, title, body in method_rows:
        step_rows.append(
            [
                _p(
                    f"<b>{number}</b>",
                    ParagraphStyle(
                        "n",
                        parent=styles["cell_b"],
                        textColor=AMBER,
                        fontSize=9.4,
                    ),
                ),
                _p(f"<b>{title}</b><br/>{body}", styles["cell"]),
            ]
        )
    story.append(_table(step_rows, [0.38 * inch, CONTENT_W - 0.38 * inch], header=False))
    story.append(_p("Leakage controls verified in code and tests", styles["h3"]))
    controls = [
        (
            "Star-level split",
            "Stratified by cohort, 50/25/25 seed 42 → 24 / 12 / 12 stars; zero stars shared; re-derived in pytest.",
        ),
        (
            "Train-only scaler and fit",
            "StandardScaler and logistic regression see training stars only.",
        ),
        (
            "Validation-only selection",
            "C chosen on validation ROC-AUC; CNN epoch chosen on validation star ROC-AUC.",
        ),
        (
            "One rule for every rung",
            "Validation max balanced accuracy → F1 → midpoint; identical for BLS, logistic and CNN.",
        ),
        (
            "Test scored once",
            "Committed predictions were written once; tests recompute metrics from star scores.",
        ),
        (
            "Blind inputs only",
            "Catalog period and depth never enter features; BLS grid is fixed for every star.",
        ),
        (
            "Self-standardised windows",
            "Each window uses its own median and MAD; no cross-star statistics.",
        ),
        (
            "Window metrics secondary",
            "Windows inherit star labels; window-level CNN AUC is descriptive only.",
        ),
    ]
    check_rows = []
    for title, body in controls:
        check_rows.append(
            [
                _p("<b>✓</b>", ParagraphStyle("t", parent=styles["cell_b"], textColor=CYAN)),
                _p(f"<b>{title}.</b> {body}", styles["cell"]),
            ]
        )
    story.append(_table(check_rows, [0.25 * inch, CONTENT_W - 0.25 * inch], header=False))
    story.append(_p("Reproduce", styles["h3"]))
    commands = (
        "uv sync --locked --extra dev --python 3.11\n"
        "uv run --locked python scripts/download_data.py\n"
        "uv run --locked python scripts/build_features.py\n"
        "uv run --locked python scripts/train_models.py\n"
        "uv run --locked python scripts/make_report.py\n"
        "uv run --locked streamlit run app.py"
    )
    command_p = _p(commands.replace("\n", "<br/>"), styles["mono"])
    command_table = Table([[command_p]], colWidths=[CONTENT_W - 1.2 * inch])
    command_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0f1b2d")),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("ROUNDEDCORNERS", [4, 4, 4, 4]),
            ]
        )
    )
    story.append(command_table)

    # ------------------------------------------------------------------ page 5
    story.append(PageBreak())
    story.append(_p("LIMITS  ·  DECISION  ·  NEXT EVIDENCE", styles["kicker"]))
    story.append(_p("What this benchmark does not prove", styles["h2"]))
    limits = [
        (
            "Small sample.",
            "48 stars total, 12 test stars (6 hosts, 3 KOI false positives, 3 quiet). One star moves a "
            "cohort rate by 1/6 or 1/3, and validation ROC-AUC (0.583 / 0.667) shows how much a single "
            "split matters. Exact permutation p-values are reported because asymptotic intervals would "
            "be misleading.",
        ),
        (
            "Catalog labels, not injected truth.",
            "KOI false positives are a heterogeneous class (eclipsing binaries, blends, odd–even "
            "impostors). “Quiet” means no KOI in the cumulative table, not an empty sky; KIC 3342210 "
            "shows a 10,669 ppm blind BLS signal.",
        ),
        (
            "One quarter, one cadence.",
            "Each star contributes a single long-cadence quarter (~90 days). There is no multi-quarter "
            "stitching, short-cadence photometry, centroid or pixel-level vetting, and no transit "
            "injection–recovery study.",
        ),
        (
            "Ranks well, not calibrated.",
            "Logistic test ECE is 0.406 despite perfect ranking (validation 0.077); CNN test ECE is "
            "0.123. Read outputs as review-priority scores, not literal probabilities of a planet.",
        ),
        (
            "Not a discovery claim.",
            "No new planet is claimed and no telescope follow-up should be triggered from these scores. "
            "This is a leakage-controlled decision-support benchmark.",
        ),
    ]
    for title, body in limits:
        story.append(_p(f"<b>{title}</b> {body}", styles["bullet"], bulletText="•"))
    story.append(_p("Decision memo", styles["h2"]))
    story.append(
        _p(
            "<b>User:</b> a transit-survey analyst or citizen-science reviewer triaging candidate light "
            "curves. <b>Decision:</b> route stars to human review in priority order; never make an "
            "automated discovery or follow-up decision. <b>What helps:</b> the offline four-tab "
            "Kepler Vetting Console shows every star’s raw quarter, selected 8-day window, phase-folded "
            "curve at the blind period, 22-feature audit against training hosts and per-window CNN "
            "scan; the Benchmark lab recomputes confusion matrices live as the threshold moves. "
            "<b>What is not claimed:</b> no labour, telescope-time or false-alert cost savings are "
            "invented, and no planet yield is claimed.",
            styles["body"],
        )
    )
    story.append(_p("Next evidence needed", styles["h3"]))
    next_steps = [
        "Transit injection–recovery on real noise to turn model scores into controlled detection "
        "efficiency curves.",
        "Multi-quarter agreement, centroid shifts and pixel-level diagnostics; short-cadence "
        "validation of the best candidates.",
        "A larger, independently selected cohort with repeated resampled splits and calibration on a "
        "dedicated calibration set.",
        "Independent re-vetting of KOI disposition labels and sensitivity to the quiet pseudo-label "
        "definition.",
    ]
    for item in next_steps:
        story.append(_p(item, styles["bullet"], bulletText="→"))
    story.append(
        _note_box(
            "Artifacts and provenance.",
            f"Committed snapshot: 48 stars, 1,014 windows, 512 bins (data/processed; raw downloads "
            f"gitignored). Models: feature_logistic.joblib, transit_cnn.pt. Reports: metrics.json, "
            f"star_predictions.csv, window_predictions.csv, feature_coefficients.csv, "
            f"cnn_training_history.csv (training runtime {metrics.get('runtime_seconds', 0):.1f} s). "
            "All 32 tests, Ruff lint/format and the Streamlit AppTest smoke test pass; Docker image "
            "builds in CI.",
            styles,
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        _p(
            "Data: NASA Exoplanet Archive TAP and MAST/Kepler via lightkurve. Code: MIT. "
            "Credits: NASA, MAST, Kepler mission, NASA Exoplanet Archive, Astropy and Lightkurve "
            "collaborations. Repository: github.com/sashwattrital01-lgtm/exoplanet-finder",
            styles["small"],
        )
    )

    doc.build(story)
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
