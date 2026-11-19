"""One look for every figure in the report. Import this before plotting:

    from analysis import style
    style.apply()
    fig, ax = plt.subplots(figsize=style.FULL_WIDTH)
    ax.plot(x, y, color=style.series_color("whisper-large-v3"))
    style.save(fig, "wer_by_group")          # -> figures/wer_by_group.pdf and .png

Rules the module encodes (so figures from different people match):
- Colour follows the MODEL, never the accent group. There are 13 accent groups, far more than any
  palette can keep apart, so groups go on an axis and are named in text. Colours are given out in
  a fixed order and a model keeps its colour in every figure.
- Whisper sizes are one family: an ordered light-to-dark blue ramp (tiny lightest, large-v3 darkest).
- Thin marks, light hairline grid, no top/right frame, one y-axis per chart.
- Figures are saved as PDF (for the report) and PNG (for slides).

The colours are a categorical palette checked for colour-blind separation (first three slots pass
all-pairs). Slot 3 (aqua) is below 3:1 contrast on white: when it is used, label the marks directly.
"""
from pathlib import Path

import matplotlib as mpl

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"

INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"

CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUES = {"250": "#86b6ef", "350": "#5598e7", "450": "#2a78d6", "550": "#1c5cab", "700": "#0d366b"}

# Fixed assignment: the same model has the same colour in every figure of the report.
MODEL_ORDER = ["whisper-large-v3", "wav2vec2-large", "mms-1b-all"]
WHISPER_SIZES = ["tiny", "base", "small", "medium", "large-v3"]

FULL_WIDTH = (6.3, 3.6)   # inches, a full text-width figure in an A4 report
HALF_WIDTH = (3.1, 2.6)


def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "text.color": INK,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,       # embed TrueType so text stays editable/selectable in the PDF
    })


def series_color(model):
    """Fixed colour per model family, for figures that compare families (Whisper vs wav2vec 2.0 vs MMS).
    An LM variant ("wav2vec2-large-lm") is drawn in its model's colour with a different marker/line style.
    For a figure of several Whisper sizes, colour every size with whisper_color() instead."""
    base = model.removesuffix("-lm")
    if base in MODEL_ORDER:
        return CATEGORICAL[MODEL_ORDER.index(base)]
    if base.startswith("whisper-"):
        raise KeyError(f"{model}: use whisper_color(size) for figures that compare Whisper sizes")
    raise KeyError(f"no colour assigned to {model!r}; add it to MODEL_ORDER in analysis/style.py")


def whisper_color(size):
    """Ordered ramp for the scale figure: the bigger the model, the darker the blue."""
    steps = ["250", "350", "450", "550", "700"]
    return BLUES[steps[WHISPER_SIZES.index(size)]]


def pct(ax, axis="x", decimals=0):
    """Format an axis holding fractions (0.15) as percentages (15%)."""
    fmt = mpl.ticker.PercentFormatter(xmax=1.0, decimals=decimals)
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def save(fig, stem, folder=FIGURES):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{stem}.pdf")
    fig.savefig(folder / f"{stem}.png", dpi=200)
    return folder / f"{stem}.pdf"
