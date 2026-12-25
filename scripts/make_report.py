from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    chart = ROOT / "reports" / "model_comparison.png"
    names = ["BLS", "Features", "CNN"]
    keys = ["BLS", "feature_logistic", "cnn"]
    roc = [metrics[key]["roc_auc"] for key in keys]
    pr = [metrics[key]["pr_auc"] for key in keys]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    x = range(len(names))
    ax.bar([v - 0.18 for v in x], roc, width=0.36, label="ROC-AUC")
    ax.bar([v + 0.18 for v in x], pr, width=0.36, label="PR-AUC")
    ax.set_ylim(0, 1)
    ax.set_xticks(list(x), names)
    ax.legend()
    ax.set_title("Held-out target benchmark")
    fig.tight_layout()
    fig.savefig(chart, dpi=160)
    plt.close(fig)

    pdf_path = ROOT / "reports" / "exoplanet_finder_executive_brief.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Exoplanet Finder", styles["Title"]),
        Paragraph("Kepler Transit Detection Research Brief", styles["Heading2"]),
        Spacer(1, 0.15 * inch),
        Paragraph(
            "A real-data benchmark comparing a BLS detector, engineered-window logistic "
            "regression, and a 1D CNN. All reported model choices were evaluated on stars "
            "held out from fitting.",
            styles["BodyText"],
        ),
        Spacer(1, 0.12 * inch),
        Paragraph("Headline result", styles["Heading2"]),
    ]
    table_data = [["Model", "ROC-AUC", "PR-AUC", "F1", "Balanced acc.", "ECE"]]
    for name, key in zip(names, keys, strict=True):
        row = metrics[key]
        table_data.append(
            [
                name,
                f"{row['roc_auc']:.3f}",
                f"{row['pr_auc']:.3f}",
                f"{row['f1']:.3f}",
                f"{row['balanced_accuracy']:.3f}",
                f"{row['ece']:.3f}",
            ]
        )
    story.append(Table(table_data, repeatRows=1))
    story.extend(
        [
            Spacer(1, 0.12 * inch),
            Image(str(chart), width=6.7 * inch, height=3.35 * inch),
            Paragraph("Data and method", styles["Heading2"]),
            Paragraph(
                "NASA Exoplanet Archive supplies confirmed Kepler planet-host catalog labels. "
                "MAST supplies real Kepler light curves. The downloader detrends and normalizes "
                "the curves and creates 8-day, 512-bin windows.",
                styles["BodyText"],
            ),
            Paragraph("Decision threshold", styles["Heading2"]),
            Paragraph(
                "A 5% false-positive-rate threshold was selected on the validation targets. "
                "The threshold and every score artifact are committed for reproduction.",
                styles["BodyText"],
            ),
            Paragraph("Limitations and next step", styles["Heading2"]),
            Paragraph(
                "This is a target-classification prototype, not a planet-discovery claim. "
                "Control stars lack confirmed Kepler planets in the selected sample but may "
                "contain false positives or undiscovered planets. Future work should add "
                "official false-positive catalogs, transit injection/recovery, uncertainty "
                "intervals, and more targets.",
                styles["BodyText"],
            ),
        ]
    )
    doc.build(story)
    print(pdf_path)


if __name__ == "__main__":
    main()
