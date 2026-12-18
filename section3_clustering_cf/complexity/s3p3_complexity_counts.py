"""
AIE425 Assignment 1 - Group 24
Author: Wael Ahmed Mohamed Maamon Elzuhairy (222101888)   Track: A
File: section3_clustering_cf/complexity/s3p3_complexity_counts.py - theoretical comparison counts, memory, imbalance (S3 Part 3, R8)
Run from the project folder: python -m section3_clustering_cf.complexity.s3p3_complexity_counts

Equations (spec Section 3 Part 3):
  C_global  = m (m - 1) / 2                         pairwise user-user comparisons without clustering
  C_cluster = sum_c m_c (m_c - 1) / 2               comparisons inside the clusters
  Reduction (%) = (1 - C_cluster / C_global) * 100
  Factor        = C_global / C_cluster
  Per target user u (we run CF for the 30 targets only, L10 slide 18):
  C_global(u) = m - 1,   C_cluster(u) = m_c(u) - 1
  Memory (64-bit = 8 bytes per value): dense global matrix m*m*8 bytes, cluster-restricted sum_c m_c*m_c*8 bytes
These are THEORETICAL counts: they exclude the cost of building the clusters (offline K-means).
Results go to results/s3_complexity/.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils import config
from utils.data_io import load_targets

OUT = config.RESULTS_DIR / "s3_complexity"
OUT.mkdir(parents=True, exist_ok=True)
KMEANS = config.RESULTS_DIR / "s3_kmeans"
BYTES = 8                      # 64-bit floating point value
GIB = 1024 ** 3
M_NEAREST = [1, 2]             # boundary relaxation: also search the M nearest clusters

targets = load_targets()

# ---- 1. global count ----
first = pd.read_csv(KMEANS / "clusters_K5.csv")
m = len(first)                                   # number of users that are clustered
C_global = m * (m - 1) // 2
dense_global_bytes = m * m * BYTES
triangle_global_bytes = C_global * BYTES
print("m =", m, " C_global =", C_global)

rows = []
target_rows = []
imbalance_rows = []
relaxed_rows = []
for K in config.K_CLUSTERS:
    clusters = pd.read_csv(KMEANS / ("clusters_K" + str(K) + ".csv"))
    sizes = clusters.groupby("cluster").size()

    # ---- 2-4. cluster count, reduction and factor ----
    C_cluster = int((sizes * (sizes - 1) // 2).sum())
    reduction = (1 - C_cluster / C_global) * 100
    factor = C_global / C_cluster

    # ---- 7. memory of the dense similarity matrices ----
    dense_cluster_bytes = int((sizes * sizes).sum()) * BYTES
    triangle_cluster_bytes = C_cluster * BYTES
    rows.append([K, int(sizes.min()), int(sizes.max()), float(sizes.mean()), C_global, C_cluster, reduction, factor,
                 dense_global_bytes / GIB, dense_cluster_bytes / GIB, triangle_global_bytes / GIB,
                 triangle_cluster_bytes / GIB, dense_cluster_bytes / dense_global_bytes * 100])

    # ---- per target user (the experiments really run for the 30 targets) ----
    cluster_of = clusters.set_index("user_id")["cluster"]
    t_cluster = cluster_of.reindex(targets["user_id"]).values
    per_user_cluster = sizes.reindex(t_cluster).values - 1
    per_user_reduction = (1 - per_user_cluster / (m - 1)) * 100
    target_rows.append([K, m - 1, per_user_cluster.mean(), per_user_reduction.mean(),
                        (m - 1) / per_user_cluster.mean(), per_user_cluster.min(), per_user_cluster.max()])

    # ---- 8. effect of cluster imbalance: the actual sizes vs perfectly equal clusters ----
    equal_size = m / K
    C_equal = K * equal_size * (equal_size - 1) / 2
    share_of_largest = (sizes.max() * (sizes.max() - 1) / 2) / C_cluster * 100
    imbalance_rows.append([K, float(sizes.std(ddof=0) / sizes.mean()), C_equal, C_cluster, C_cluster / C_equal,
                           float(share_of_largest), float(sizes.max() / equal_size)])

    # ---- boundary-relaxed clustering: own cluster + the M nearest other clusters (centroid distance) ----
    centroids = pd.read_csv(KMEANS / ("centroids_K" + str(K) + ".csv")).set_index("cluster")
    z = centroids[["z_mean_rating", "z_log_activity", "z_rating_std"]]
    for M in M_NEAREST:
        counts = []
        for c in t_cluster:
            d = np.sqrt(((z.values - z.loc[c].values) ** 2).sum(axis=1))
            order = [j for j in np.argsort(d) if z.index[j] != c][:M]
            extra = sizes.reindex(z.index[order]).sum()
            counts.append((sizes[c] - 1) + extra)
        counts = np.array(counts)
        relaxed_rows.append([K, M, counts.mean(), (1 - counts.mean() / (m - 1)) * 100, (m - 1) / counts.mean()])

summary = pd.DataFrame(rows, columns=["K", "smallest_cluster", "largest_cluster", "average_cluster", "C_global",
                                      "C_cluster", "reduction_%", "reduction_factor",
                                      "dense_global_GiB", "dense_cluster_GiB", "triangle_global_GiB",
                                      "triangle_cluster_GiB", "dense_cluster_as_%_of_global"])
summary.to_csv(OUT / "comparison_counts_by_K.csv", index=False)
print(summary.round(2).to_string())

per_target = pd.DataFrame(target_rows, columns=["K", "global_comparisons_per_target", "cluster_comparisons_per_target_avg",
                                                "per_target_reduction_%", "per_target_factor",
                                                "smallest_target_cluster", "largest_target_cluster"])
per_target.to_csv(OUT / "per_target_counts_by_K.csv", index=False)
print(per_target.round(2).to_string())

imbalance = pd.DataFrame(imbalance_rows, columns=["K", "size_variation_(std/mean)", "C_if_equal_clusters", "C_actual",
                                                  "actual_over_equal", "largest_cluster_share_of_C_%",
                                                  "largest_over_average_size"])
imbalance.to_csv(OUT / "cluster_imbalance_by_K.csv", index=False)
print(imbalance.round(3).to_string())

relaxed = pd.DataFrame(relaxed_rows, columns=["K", "nearest_clusters_searched_M", "comparisons_per_target_avg",
                                              "per_target_reduction_%", "per_target_factor"])
relaxed.to_csv(OUT / "relaxed_search_cost_by_K.csv", index=False)
print(relaxed.round(2).to_string())

# ---- plots ----
plt.figure(figsize=(7, 4.5))
plt.plot(summary["K"], summary["reduction_%"], marker="o", label="all users (C_cluster vs C_global)")
plt.plot(per_target["K"], per_target["per_target_reduction_%"], marker="s", label="per target user (m_c - 1 vs m - 1)")
plt.title("Theoretical reduction in similarity comparisons vs number of clusters K")
plt.xlabel("Number of clusters K")
plt.ylabel("Reduction in comparisons (%)")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "reduction_vs_K.png", dpi=150)
plt.close()

plt.figure(figsize=(7, 4.5))
plt.plot(imbalance["K"], imbalance["actual_over_equal"], marker="o")
plt.axhline(1.0, color="gray", linestyle="--")
plt.title("Cost of unequal cluster sizes: actual comparisons / comparisons with equal clusters")
plt.xlabel("Number of clusters K")
plt.ylabel("C_actual / C_equal")
plt.tight_layout()
plt.savefig(OUT / "imbalance_vs_K.png", dpi=150)
plt.close()
