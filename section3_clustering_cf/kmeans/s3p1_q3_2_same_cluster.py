"""
AIE425 Assignment 1 - Group 24
Author: Ahmed Marwan Salman Hussien (222100171)   Track: C
File: section3_clustering_cf/kmeans/s3p1_q3_2_same_cluster.py - Q3.2: can users in the same cluster have a negative Pearson?
Run from the project folder: python -m section3_clustering_cf.kmeans.s3p1_q3_2_same_cluster
"""

import json
import pandas as pd
from utils import config

out = config.RESULTS_DIR / "s3_kmeans"
K = json.load(open(out / "chosen_K.json"))["K"]

sims = pd.read_pickle(config.PROCESSED_DIR / "cs1_similarities.pkl")
cluster = pd.read_csv(out / f"clusters_K{K}.csv").set_index("user_id")["cluster"]

# only pairs where Pearson is defined
sims = sims[sims["pearson"].notna()].copy()
sims["same_cluster"] = sims["target"].map(cluster).values == sims["neighbor"].map(cluster).values

rows = []
for same, group in sims.groupby("same_cluster"):
    rows.append(["same cluster" if same else "different clusters", len(group),
                 (group["pearson"] < 0).sum(), (group["pearson"] < 0).mean() * 100])
summary = pd.DataFrame(rows, columns=["pairs", "count", "negative_pearson", "negative_%"])
summary.to_csv(out / "q3_2_negative_pearson.csv", index=False)
print("K =", K)
print(summary.round(1).to_string(index=False))

same = sims[sims["same_cluster"]]
print("targets with a negative neighbor in their own cluster:",
      same[same["pearson"] < 0]["target"].nunique(), "of", sims["target"].nunique())

# strongest examples: Pearson = -1 with at least 10 shared books
examples = same[same["n_common"] >= 10].sort_values(["pearson", "n_common"], ascending=[True, False]).head(5)
examples = examples[["target", "neighbor", "n_common", "raw_cosine", "pearson"]]
examples["cluster"] = examples["target"].map(cluster).values
examples.to_csv(out / "q3_2_examples.csv", index=False)
print(examples.round(3).to_string(index=False))
