"""Qualité de prédiction du modèle d'issue selon l'écart de drapeaux réel.

Rejoue le split de validation de ``gnn evaluate-outcome`` et trace :
1. l'exactitude et la confiance moyenne par écart réel (7-0, 6-1, ... / 5-0, 4-1, 3-2) ;
2. la courbe de calibration (probabilité prédite vs fréquence observée).

Usage :
    python scripts/plot_outcome_by_margin.py --model runs/outcome_20260928_234326/best.pt
"""
import sys
sys.path.insert(0, "src")

import argparse
from functools import partial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from kata_pipeline.gnn.config import load_gnn_config
from kata_pipeline.gnn.data.dataset import build_training_manifest, split_manifest
from kata_pipeline.gnn.data.dataset_hier import (
    PerformancePairDataset,
    collate_pairs,
    compute_in_channels,
)
from kata_pipeline.gnn.models.kata_model import KataOutcomeComparator
from kata_pipeline.gnn.repro import get_device, load_checkpoint
from kata_pipeline.gnn.skeletons import get_schema

JUDGES = {"K1": 7, "SA": 5}

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--config", type=Path, default=None)
parser.add_argument("--out", type=Path, default=None, help="PNG de sortie (défaut : à côté du modèle)")
parser.add_argument("--exclude-competition", nargs="*", default=[],
                    help="Compétitions à retirer du manifeste (rejoue un split plus ancien)")
parser.add_argument("--only-competition", nargs="*", default=[],
                    help="Évalue tous les matchs de ces compétitions, sans split (données jamais vues)")
args = parser.parse_args()

cfg = load_gnn_config(args.config)
device = get_device()
schema = get_schema(cfg.skeleton.schema_name)
model = KataOutcomeComparator(cfg.model, schema, compute_in_channels(cfg.preprocess)).to(device)
load_checkpoint(args.model, model, map_location=str(device))
model.eval()

manifest = build_training_manifest(cfg)
manifest = manifest[~manifest["competition"].isin(args.exclude_competition)].reset_index(drop=True)
if args.only_competition:
    val_df = manifest[manifest["competition"].isin(args.only_competition)].reset_index(drop=True)
else:
    _, val_df = split_manifest(manifest, cfg.train.val_ratio, cfg.train.seed, cfg.train.split_by)
val_ds = PerformancePairDataset(val_df, cfg, train=False)
by_pose = val_df.set_index("pose_path")
collate = partial(collate_pairs, max_windows=cfg.preprocess.max_windows)

rows = []
with torch.no_grad():
    for winner_path, loser_path in val_ds.pairs:
        batch = collate([{
            "xa": torch.from_numpy(val_ds._windows(winner_path)).float(),
            "xb": torch.from_numpy(val_ds._windows(loser_path)).float(),
            "label": torch.tensor(0.0),
        }])
        xa, ma = batch["xa"].to(device), batch["mask_a"].to(device)
        xb, mb = batch["xb"].to(device), batch["mask_b"].to(device)
        # Moyenne des deux ordres : P(le vrai vainqueur gagne).
        p_ab = torch.sigmoid(model(xa, ma, xb, mb)["logit"]).item()
        p_ba = torch.sigmoid(model(xb, mb, xa, ma)["logit"]).item()
        p_win = ((1.0 - p_ab) + p_ba) / 2.0
        win = by_pose.loc[winner_path]
        ctype = str(win["competition_type"])
        n_judges = JUDGES.get(ctype)
        flags = win["flag_result"]
        if n_judges is None or pd.isna(flags) or flags <= n_judges / 2:
            margin = "inconnu"
        else:
            margin = f"{int(flags)}-{n_judges - int(flags)}"
        rows.append({"competition": win["competition"], "type": ctype, "margin": margin,
                     "p_win": p_win, "correct": p_win >= 0.5})

df = pd.DataFrame(rows)
out = args.out or args.model.with_name("outcome_by_margin.png")
df.to_csv(out.with_suffix(".csv"), index=False)

# Ordre d'affichage : du plus large au plus serré, K1 puis SA.
order = [f"{k}-{7 - k}" for k in (7, 6, 5, 4)] + [f"{k}-{5 - k}" for k in (5, 4, 3)]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

for i, ctype in enumerate(["K1", "SA"]):
    sub = df[df["type"] == ctype]
    margins = [m for m in order if m in set(sub["margin"])
               and int(m.split("-")[0]) + int(m.split("-")[1]) == JUDGES[ctype]]
    stats = sub.groupby("margin").agg(acc=("correct", "mean"), conf=("p_win", "mean"),
                                      n=("correct", "size")).reindex(margins)
    x = np.arange(len(margins)) + i * (len(order[:4]) + 1)
    bars = ax1.bar(x - 0.2, stats["acc"], 0.4, label=f"{ctype} exactitude",
                   color=["#3b6fb6", "#c0504d"][i])
    ax1.bar(x + 0.2, stats["conf"], 0.4, label=f"{ctype} P(vainqueur) moyenne",
            color=["#9dbbe3", "#e6a5a3"][i])
    for xi, bar, n in zip(x, bars, stats["n"]):
        ax1.text(xi - 0.2, bar.get_height() + 0.02, f"n={n}", ha="center", fontsize=8)
ticks, labels = [], []
for i, ctype in enumerate(["K1", "SA"]):
    ms = [m for m in order if int(m.split("-")[0]) + int(m.split("-")[1]) == JUDGES[ctype]]
    present = [m for m in ms if m in set(df.loc[df["type"] == ctype, "margin"])]
    ticks += list(np.arange(len(present)) + i * 5)
    labels += [f"{ctype} {m}" for m in present]
ax1.set_xticks(ticks, labels, rotation=30)
ax1.axhline(0.5, color="grey", ls="--", lw=1)
ax1.set_ylim(0, 1.35)
ax1.set_ylabel("proportion")
ax1.set_title("Exactitude par écart de drapeaux réel (validation)")
ax1.legend(fontsize=8, loc="upper center", ncol=2)

# Courbe de calibration sur les deux ordres (label équilibré).
p = np.concatenate([df["p_win"], 1 - df["p_win"]])
y = np.concatenate([np.ones(len(df)), np.zeros(len(df))])
bins = np.linspace(0, 1, 6)
idx = np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2)
centers, freq, counts = [], [], []
for b in range(len(bins) - 1):
    mask = idx == b
    if mask.any():
        centers.append(p[mask].mean())
        freq.append(y[mask].mean())
        counts.append(int(mask.sum()))
ax2.plot([0, 1], [0, 1], color="grey", ls="--", lw=1, label="calibration parfaite")
ax2.plot(centers, freq, "o-", color="#3b6fb6", label="modèle")
for c, f, n in zip(centers, freq, counts):
    ax2.annotate(f"n={n}", (c, f), textcoords="offset points", xytext=(5, -12), fontsize=8)
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
ax2.set_xlabel("probabilité prédite")
ax2.set_ylabel("fréquence observée")
ax2.set_title("Courbe de calibration (reliability diagram)")
ax2.legend(fontsize=8)

fig.suptitle(f"{args.model} — {len(df)} paires de validation")
fig.tight_layout()
fig.savefig(out, dpi=120)

print(df.groupby(["type", "margin"]).agg(n=("correct", "size"), exactitude=("correct", "mean"),
                                          p_vainqueur=("p_win", "mean")).round(3))
print(f"Graphique : {out}")
