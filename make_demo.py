"""Render the 1280x860 dark demo card for Day 30 from results.json."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.load(open("results.json"))["final"]
BG, FG, DIM = "#0d1117", "#c9d1d9", "#8b949e"
plt.rcParams.update({"font.family": "DejaVu Sans Mono", "text.color": FG,
                     "axes.labelcolor": FG, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.edgecolor": "#30363d"})
TASKS = ["0-1", "2-3", "4-5", "6-7", "8-9"]

fig = plt.figure(figsize=(12.8, 8.6), dpi=100, facecolor=BG)
fig.text(0.045, 0.945, "DAY 30  |  0% ON TASK 1 AFTER FIVE TASKS, 94% WITH 800 EXAMPLES",
         fontsize=20, weight="bold", color="#ffffff")
fig.text(0.045, 0.897, "Split MNIST, one MLP trained on five pairs of digits in sequence, test scored once per configuration",
         fontsize=11, color=DIM)

for k, (key, title) in enumerate([("naive", "no replay"), ("replay_80perclass", "replay 80/class")]):
    ax = fig.add_axes([0.075 + k * 0.29, 0.42, 0.225, 0.40])
    M = np.array(R[key]["matrix"])
    im = ax.imshow(M, cmap="magma", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(5)); ax.set_xticklabels(TASKS, fontsize=9)
    ax.set_yticks(range(5)); ax.set_yticklabels([f"after {i+1}" for i in range(5)], fontsize=9)
    ax.set_ylabel("accuracy after learning", fontsize=8.5)
    ax.set_xlabel("evaluated on task", fontsize=9)
    ax.set_title(title, fontsize=9.8, color=FG, loc="left", pad=6)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{M[i, j]*100:.0f}", ha="center", va="center", fontsize=8.5,
                    color="#ffffff" if M[i, j] < 0.6 else "#0d1117")

# ---- right: summary table ----
x0 = 0.70
fig.text(x0, 0.795, "AFTER ALL FIVE TASKS", fontsize=10.5, color=DIM)
fig.text(x0, 0.755, "final accuracy, avg over 5 tasks", fontsize=9.5, color=DIM)
rows = [("naive", "naive", "#f0883e"), ("replay 80/class", "replay_80perclass", "#3fb950"),
        ("joint training (all data)", "joint_upper_bound", "#8b949e")]
for i, (label, key, col) in enumerate(rows):
    y = 0.700 - i * 0.075
    fig.text(x0, y, label, fontsize=10.5, color=col if key != "joint_upper_bound" else FG)
    fig.text(x0 + 0.245, y, f"{R[key]['final_avg']*100:.1f}%", fontsize=12, ha="right",
             color=col if key != "joint_upper_bound" else FG, fontweight="bold")

fig.text(x0, 0.470, "task 1 alone", fontsize=10.5, color=DIM)
fig.text(x0, 0.435, "naive 100% -> 0.0%", fontsize=10, color="#f0883e")
fig.text(x0, 0.400, "replay 100% -> 93.9%", fontsize=10, color="#3fb950")

grid = json.load(open("results.json"))["replay_selection"]["grid"]
fig.text(x0, 0.330, "replay sweep (validation)", fontsize=9.5, color=DIM)
for i, g in enumerate(grid):
    y = 0.295 - i * 0.036
    fig.text(x0, y, f"{g['replay_per_class']:>3} /class", fontsize=9.5, color=FG)
    fig.text(x0 + 0.16, y, f"{g['val_avg_accuracy']*100:5.1f}%", fontsize=9.5, color=FG)

fig.text(0.045, 0.330, "800 saved examples are 1.6% of the", fontsize=10.5, color=FG)
fig.text(0.045, 0.295, "training set, and they hold 90.1% of the", fontsize=10.5, color=FG)
fig.text(0.045, 0.260, "97.6% that joint training reaches.", fontsize=10.5, color=FG)
fig.text(0.045, 0.190, "Forgetting is not gradual: the naive", fontsize=10.5, color=DIM)
fig.text(0.045, 0.155, "network loses each task completely as", fontsize=10.5, color=DIM)
fig.text(0.045, 0.120, "soon as the next two digits arrive.", fontsize=10.5, color=DIM)

fig.text(0.045, 0.062, "Protocol: 50,000 training images for fitting, 10,000 held out for validation, MNIST test set (10,000) scored once.", fontsize=9.5, color=DIM)
fig.text(0.045, 0.032, "Replay size chosen on validation; lr, epochs and architecture fixed before any run. MLP 784-256-256-10.", fontsize=9.5, color=DIM)
fig.text(0.955, 0.006, "github.com/youssefdahroug/ai-continual", fontsize=9.5, color="#2f81f7", ha="right")

fig.savefig("demo.png", facecolor=BG)
print("wrote demo.png")
