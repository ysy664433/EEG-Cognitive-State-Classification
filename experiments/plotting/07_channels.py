import numpy as np
import pandas as pd
import mne
from matplotlib.patches import Circle, Arc
from _report import plt, save, grouped, BLUE, INK, MODELS
from _tables import read_csv, matrix, electrodes
from _output import want_single

# Project standard electrode positions onto a top view, nose up.
montage_name = ("colin27_1005" if "colin27_1005" in mne.channels.get_builtin_montages()
                else "standard_1005")
montage = mne.channels.make_standard_montage(montage_name)
positions = {name.lower(): xyz for name, xyz in montage.get_positions()["ch_pos"].items()}
masks = read_csv("effects/electrodes.csv")
masks["group"] = masks.group.astype(str).str.strip().str.lower()
masks["electrode"] = masks.electrode.str.strip(". ").str.lower()
groups = {key: set(d.electrode) for key, d in masks.groupby("group")}
full = groups["base"]
channels = sorted(full)
xyz = np.array([positions[c] for c in channels])
center = np.linalg.lstsq(np.c_[2*xyz, np.ones(len(xyz))], (xyz**2).sum(axis=1), rcond=None)[0][:3]
x, y, z = (xyz-center).T
theta = np.arctan2(y, x)
radius = np.arctan2(np.hypot(x,y), z)
xy = np.c_[np.cos(theta), np.sin(theta)] * (.94*radius/radius.max())[:,None]

keys = ["full", "motor", "posterior", "central"]
regions = [v for v in groups.values() if len(v) == 15]
motor = max(regions, key=lambda v: len(v & {"c3", "cz", "c4"}))
posterior = next(v for v in regions if v != motor)
central = next(v for v in groups.values() if len(v) == 3)
sets = [full, motor, posterior, central]

# Keep the original full-channel BA and the actual BA of each reduced input.
# The paired baselines for the changes in figure 09 can differ by condition.
labels = ["全部 64 通道", "运动区 15 通道", "后部 15 通道", "中央 3 通道"]
full_scores = matrix(read_csv("effects/scores.csv"), "condition", "mean").loc["base"]
reduced = matrix(electrodes(), "region", "ba")
scores = pd.DataFrame([full_scores, *[reduced.loc[k] for k in keys[1:]]], index=labels)


def scalp(ax, selected):
    ax.add_patch(Circle((0,0), 1, fill=False, color=INK, lw=1.2))
    ax.plot([-.13,0,.13], [.995,1.13,.995], color=INK, lw=1.2)
    for sign in (-1,1):
        ax.add_patch(Arc((sign,0), .19,.43, theta1=90 if sign<0 else -90,
                         theta2=270 if sign<0 else 90, color=INK))
    ax.scatter(*xy.T, c=[BLUE if c in selected else "#D9DFE8" for c in channels],
               s=[30 if c in selected else 17 for c in channels], edgecolor="white", lw=.45)
    ax.set(aspect="equal", xlim=(-1.15,1.15), ylim=(-1.08,1.16))
    ax.axis("off")


fig = plt.figure(figsize=(12, 7), layout="constrained")
grid = fig.add_gridspec(2, 4, height_ratios=[1, 1.5])
for i, selected in enumerate(sets):
    ax = fig.add_subplot(grid[0,i])
    scalp(ax, selected)
    ax.text(0, 1, f"({'abcd'[i]})", transform=ax.transAxes, weight="bold")
ax = fig.add_subplot(grid[1,:])
grouped(ax, scores)
ax.text(0, 1.03, "(e)", transform=ax.transAxes, weight="bold")
save(fig, "07-channels")
for key, selected in zip(keys, sets):
    if not want_single(f"07-channels-{key}"):
        continue
    fig, ax = plt.subplots(figsize=(3.4,3.4))
    scalp(ax, selected)
    save(fig, f"07-channels-{key}", single=True)
if want_single("07-channels-scores"):
    fig, ax = plt.subplots(figsize=(8,4.5), layout="constrained")
    grouped(ax, scores)
    save(fig, "07-channels-scores", single=True)
