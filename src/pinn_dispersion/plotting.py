"""Publication plotting style backed by the local SciencePlots repo copy.

Uses the bundled SciencePlots styles without installing the package:
register the styles directory in matplotlib's style library, then apply
'science' + 'ieee' + 'no-latex' (+ high-vis colors) for paper figures.
"""

from __future__ import annotations

import os

import matplotlib as mpl
import matplotlib.pyplot as plt

SP_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "SciencePlots", "SciencePlots-master", "src", "scienceplots", "styles",
)

_registered = False


def register_styles():
    global _registered
    if not _registered:
        mpl.style.core.USER_LIBRARY_PATHS.append(SP_ROOT)
        mpl.style.reload_library()
        _registered = True


def use_science(context="paper"):
    """Apply the SciencePlots style via full file paths (no LaTeX available).

    matplotlib's stylelib registration API changed across versions; passing
    explicit .mplstyle file paths to plt.style.use is stable everywhere.
    """
    paths = [os.path.join(SP_ROOT, "science.mplstyle")]
    if context == "paper":
        paths += [os.path.join(SP_ROOT, "journals", "ieee.mplstyle"),
                  os.path.join(SP_ROOT, "color", "high-vis.mplstyle")]
    elif context == "talk":
        paths += [os.path.join(SP_ROOT, "color", "bright.mplstyle")]
    paths += [os.path.join(SP_ROOT, "misc", "no-latex.mplstyle")]  # last: wins
    plt.style.use(paths)
    mpl.rcParams["figure.dpi"] = 150


def save_figure(fig, out_dir, name):
    """Save as PNG (300 dpi) and PDF, closing the figure."""
    os.makedirs(out_dir, exist_ok=True)
    for ext, kw in [("png", dict(dpi=300)), ("pdf", {})]:
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"saved {name}.png/.pdf", flush=True)
