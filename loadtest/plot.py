"""Charts of the load tests for the design doc.

uv run --group eda python loadtest/plot.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "docs" / "img"
STEPS = ["#86b6ef", "#2b6cb0", "#12355f"]  # one hue, more processes or agents is darker
ORANGE, INK, MUTED = "#dd6b20", "#1a202c", "#718096"


def line(ax: Axes, x: pd.Series, y: pd.Series, color: str, label: str, dy: float = 0) -> None:
    ax.plot(x, y, color=color, lw=2, marker="o", ms=6, mec="white", mew=1, label=label)
    ax.annotate(
        label,
        (x.iloc[-1], y.iloc[-1]),
        xytext=(7, dy),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color=INK,
    )


def target(ax: Axes, value: float, text: str, x: float = 0.01, dy: float = 4) -> None:
    ax.axhline(value, color=MUTED, lw=1, ls="--")
    ax.annotate(
        text,
        (x, value),
        xycoords=("axes fraction", "data"),
        xytext=(0, dy),
        textcoords="offset points",
        fontsize=8,
        color=MUTED,
    )


def log_scale(ax: Axes, ticks: list[int]) -> None:
    """Log scale with plain numbers instead of powers of ten."""
    ax.set_yscale("log")
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.yaxis.set_minor_locator(NullLocator())


def api() -> None:
    data = pd.read_csv(DATA / "load_api.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for color, (n, part) in zip(STEPS, data.groupby("processes"), strict=True):
        name = {1: "1 процесс", 2: "2 процесса", 4: "4 процесса"}[int(str(n))]
        line(ax, part.target_rps, part.p95_ms, color, name, dy=9 if n == 2 else 0)
    target(ax, 200, "требование 200 мс")
    log_scale(ax, [2, 5, 10, 20, 50, 100, 200, 400])
    ax.set_xlabel("отправлено запросов в секунду")
    ax.set_ylabel("p95 задержки, мс")
    ax.set_title("95% запросов к API быстрее этого времени")
    ax.margins(x=0.12)
    fig.tight_layout()
    fig.savefig(OUT / "load_api.png")


def pr_flow() -> None:
    data = pd.read_csv(DATA / "load_pr_flow.csv")
    group = ["durations", "kind", "slots", "load"]
    p90 = data.groupby(group).first_status_min.quantile(0.9).reset_index()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.9))
    burst = p90[p90.kind == "burst"]
    for source, color, name in (
        ("skillsbench", ORANGE, "запуск около 5 мин"),
        ("stand", STEPS[1], "запуск около 20 с"),
    ):
        part = burst[burst.durations == source]
        line(ax1, part.load, part.first_status_min, color, name)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    log_scale(ax1, [2, 5, 10, 20, 40, 100, 200, 400])
    target(ax1, 40, "требование 40 мин", x=0.42)
    ax1.set_xlabel("сколько PR пришло одновременно, 8 агентов")
    ax1.set_title("Пачка PR")
    day = p90[p90.kind == "day"]
    for color, (slots, part) in zip(STEPS, day.groupby("slots"), strict=True):
        line(ax2, part.load, part.first_status_min, color, f"{slots} агентов")
    log_scale(ax2, [10, 20, 40, 100, 200, 400])
    target(ax2, 40, "требование 40 мин", dy=-11)
    ax2.set_xticks([1, 2, 3, 4])
    ax2.set_xlabel("PR в час, запуск около 5 мин")
    ax2.set_title("Рабочий день, 8 часов")
    for ax in (ax1, ax2):
        ax.set_ylabel("p90 ожидания первого статуса, мин")
        ax.margins(x=0.22)
    fig.tight_layout()
    fig.savefig(OUT / "load_pr_flow.png")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
        }
    )
    api()
    pr_flow()


if __name__ == "__main__":
    main()
