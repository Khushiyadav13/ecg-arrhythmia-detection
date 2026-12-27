"""Replay the C++ engine's results as a scrolling ECG dashboard.

python python/dashboard.py              show record 233
python python/dashboard.py 100 --save   save results/demo.gif for record 100
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

FS, WINDOW, FPS = 360, 6, 10          # samples/s, seconds on screen, frames/s
SECONDS = 15                          # length of the replay
COLORS = {"N": "tab:green", "S": "tab:orange", "V": "tab:red", "F": "tab:purple", "Q": "gray"}

args = [a for a in sys.argv[1:] if a != "--save"]
record = args[0] if args else "233"

signal = np.fromfile(f"data/ref/records/{record}.sig", dtype="<f8")[:(SECONDS + 1) * FS]
beats = []
with open(f"results/live/{record}.csv") as f:
    next(f)
    for line in f:
        r, label, bpm, compute, delay = line.strip().split(",")
        shown_at = (int(r) + float(delay) * FS / 1000) / FS   # when the engine had the answer
        beats.append((int(r), label, float(bpm), float(compute), shown_at))

fig, ax = plt.subplots(figsize=(9, 4), dpi=90)
low, high = signal.min(), signal.max()


def draw(frame):
    now = frame / FPS
    start = max(0.0, now - WINDOW)
    ax.clear()
    i, j = int(start * FS), int(now * FS)
    ax.plot(np.arange(i, j) / FS, signal[i:j], color="black", linewidth=0.9)
    ready = [b for b in beats if b[4] <= now]
    for r, label, *_ in ready:
        if r / FS >= start:
            ax.plot(r / FS, signal[r], "o", color=COLORS[label])
            ax.text(r / FS, signal[r] + 0.08 * (high - low), label, color=COLORS[label],
                    ha="center", fontweight="bold", clip_on=True)
    ax.set_xlim(start, start + WINDOW)
    ax.set_ylim(low - 0.1 * (high - low), high + 0.2 * (high - low))
    ax.set_xlabel("time (s)")
    ax.set_ylabel("ECG (mV)")
    if ready:
        _, label, bpm, compute, _ = ready[-1]
        ax.set_title(f"Record {record}   |   {bpm:.0f} BPM   |   last beat: {label}   |   "
                     f"compute {compute:.3f} ms")


animation = FuncAnimation(fig, draw, frames=SECONDS * FPS, interval=1000 / FPS, repeat=False)
fig.tight_layout(pad=2)
if "--save" in sys.argv:
    animation.save("results/demo.gif", writer=PillowWriter(fps=FPS))
    print("saved results/demo.gif")
else:
    plt.show()