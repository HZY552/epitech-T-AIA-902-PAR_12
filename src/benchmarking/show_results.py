"""Interactive viewer for benchmark figures.

Opens a Matplotlib window that lets you browse through all PNGs under results/
with the left/right arrow keys (Home/End to jump, q to quit).

Usage:
    python -m src.benchmarking.show_results [--results results/]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results", help="Directory holding PNG figures")
    args = parser.parse_args()

    paths = sorted(Path(args.results).glob("*.png"))
    if not paths:
        print(f"No PNG figures found in {args.results}/.")
        sys.exit(1)

    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if not has_display:
        print("No DISPLAY/WAYLAND_DISPLAY detected — cannot open a graphical window.")
        print("Available figures:")
        for p in paths:
            print(f"  - {p}")
        sys.exit(0)

    import matplotlib

    # Ensure an interactive backend before importing pyplot.
    for backend in ("TkAgg", "Qt5Agg", "GTK3Agg"):
        try:
            matplotlib.use(backend, force=True)
            break
        except Exception:
            continue

    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    state = {"idx": 0}
    fig, ax = plt.subplots(figsize=(13, 9))
    fig.canvas.manager.set_window_title("Taxi Driver — Benchmark figures")

    def show(i: int):
        ax.clear()
        img = mpimg.imread(paths[i])
        ax.imshow(img)
        ax.set_title(f"[{i + 1}/{len(paths)}]  {paths[i].name}\n"
                     "← / → navigate · Home/End first/last · q quit",
                     fontsize=11)
        ax.axis("off")
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key == "right":
            state["idx"] = (state["idx"] + 1) % len(paths)
        elif event.key == "left":
            state["idx"] = (state["idx"] - 1) % len(paths)
        elif event.key == "home":
            state["idx"] = 0
        elif event.key == "end":
            state["idx"] = len(paths) - 1
        elif event.key in ("q", "escape"):
            plt.close(fig)
            return
        else:
            return
        show(state["idx"])

    fig.canvas.mpl_connect("key_press_event", on_key)
    show(0)
    plt.show()


if __name__ == "__main__":
    main()
