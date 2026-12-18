"""
AIE425 Assignment 1 - Group 24
Author: Wael Ahmed Mohamed Maamon Elzuhairy (222101888)   Track: A
File: section3_clustering_cf/complexity/s3p3_complexity_runtime.py - measured runtime of global vs clustered CF (S3 Part 3, R8)
Run from the project folder: python -m section3_clustering_cf.complexity.s3p3_complexity_runtime

For the 30 target users, mean-centered cosine CF (beta 40, k 40 = best user-based configuration) is run
  - globally: the target is compared with every other user
  - strictly inside its cluster, for K in {5, 10, 15, 20, 30, 50}
and the real execution time of two stages is measured separately with time.perf_counter():
  similarity stage : similarity of the target with every user in the search space (+ discount)
  prediction stage : predicted ratings of the target's test pairs from the best neighbors
The same test pairs are used for every method. Measured time is reported separately from the theoretical
comparison counts (s3p3_complexity_counts.py). Results go to results/s3_complexity/.
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils import config
from utils.data_io import load_split, load_targets
from utils.metrics import evaluate
from section2_neighborhood_cf.user_based.user_cf import prepare, ratings_of, predict

OUT = config.RESULTS_DIR / "s3_complexity"
OUT.mkdir(parents=True, exist_ok=True)
KMEANS = config.RESULTS_DIR / "s3_kmeans"

BETA = 40
K_NEIGHBORS = 40
MEASURE = "mean_centered_cosine"
COLUMN = "mean_centered_cosine_b40"


def similarity_stage(data, target, allowed):
    # mean-centered cosine of the target with every user in 'allowed' (row numbers of data["users"])
    users = data["users"]
    t = np.searchsorted(users, target)
    t_books, t_ratings = ratings_of(data, t)
    position = np.full(len(data["books"]), -1)
    position[t_books] = np.arange(len(t_books))
    mean_t = data["means"][target]

    rows = []
    for v in allowed:
        if v == t:
            continue
        v_books, v_ratings = ratings_of(data, v)
        keep = position[v_books] >= 0
        n = int(keep.sum())
        if n == 0:
            continue                                    # no common books: undefined, not 0
        x = t_ratings[position[v_books[keep]]] - mean_t
        y = v_ratings[keep] - data["means"][users[v]]
        bottom = np.sqrt(np.sum(x ** 2)) * np.sqrt(np.sum(y ** 2))
        sim = np.sum(x * y) / bottom if bottom > 0 else np.nan
        rows.append([users[v], n, sim])

    sims = pd.DataFrame(rows, columns=["neighbor", "n_common", MEASURE])
    sims[COLUMN] = sims[MEASURE] * np.minimum(sims["n_common"], BETA) / BETA   # DS = sim * min(n, beta) / beta
    return sims


# ---- data: the full 80% training part and the test pairs of the 30 target users ----
train = load_split("train")
test = load_split("test")
targets = load_targets()
test_pairs = test[test["user_id"].isin(targets["user_id"])]

t0 = time.perf_counter()
data = prepare(train)
prepare_seconds = time.perf_counter() - t0
print("prepare (sparse matrix, user means, rater sets):", round(prepare_seconds, 1), "s")

methods = [("global", None)] + [("cluster_K" + str(K), K) for K in config.K_CLUSTERS]

per_target_rows = []
prediction_rows = []
for name, K in methods:
    if K is not None:
        clusters = pd.read_csv(KMEANS / ("clusters_K" + str(K) + ".csv")).set_index("user_id")["cluster"]
        row_cluster = clusters.reindex(data["users"]).values      # cluster of every user row
    for target in targets["user_id"]:
        if K is None:
            allowed = np.arange(len(data["users"]))
        else:
            c = clusters[target]
            allowed = np.where(row_cluster == c)[0]

        t1 = time.perf_counter()
        sims = similarity_stage(data, target, allowed)
        sim_seconds = time.perf_counter() - t1

        mine = test_pairs[test_pairs["user_id"] == target]
        t2 = time.perf_counter()
        results = []
        for book, actual in zip(mine["book_id"], mine["rating"]):
            pred, n_used = predict(data, sims, target, book, MEASURE, COLUMN, K_NEIGHBORS)
            results.append([name, target, book, actual, pred, n_used])
        pred_seconds = time.perf_counter() - t2

        per_target_rows.append([name, target, len(allowed) - 1, sim_seconds, pred_seconds])
        prediction_rows.extend(results)
    print(name, "done")

per_target = pd.DataFrame(per_target_rows, columns=["method", "target", "users_compared", "similarity_seconds",
                                                    "prediction_seconds"])
per_target.to_csv(OUT / "runtime_per_target.csv", index=False)
predictions = pd.DataFrame(prediction_rows, columns=["method", "target", "book", "actual", "pred", "n_used"])
predictions.to_csv(OUT / "predictions_global_vs_cluster.csv", index=False)

# ---- summary per method: time, theoretical reduction, accuracy ----
counts = pd.read_csv(OUT / "per_target_counts_by_K.csv").set_index("K")
base = per_target[per_target["method"] == "global"]
base_sim = base["similarity_seconds"].sum()
base_pred = base["prediction_seconds"].sum()

rows = []
for name, K in methods:
    part = per_target[per_target["method"] == name]
    sim_total = part["similarity_seconds"].sum()
    pred_total = part["prediction_seconds"].sum()
    p = predictions[predictions["method"] == name]
    r = evaluate(p["actual"].values, p["pred"].values)
    if K is None:
        theory = 0.0
    else:
        theory = counts.loc[K, "per_target_reduction_%"]
    rows.append([name, part["users_compared"].mean(), theory,
                 sim_total, pred_total, sim_total + pred_total,
                 (1 - sim_total / base_sim) * 100, (1 - pred_total / base_pred) * 100,
                 (1 - (sim_total + pred_total) / (base_sim + base_pred)) * 100,
                 base_sim / sim_total, (base_sim + base_pred) / (sim_total + pred_total),
                 r["MAE"], r["RMSE"], r["coverage"], r["n_predicted"], p["n_used"].mean()])
summary = pd.DataFrame(rows, columns=["method", "users_compared_per_target", "theoretical_reduction_%",
                                      "similarity_seconds", "prediction_seconds", "total_seconds",
                                      "measured_similarity_reduction_%", "measured_prediction_reduction_%",
                                      "measured_total_reduction_%", "similarity_speedup", "total_speedup",
                                      "MAE", "RMSE", "coverage_%", "n_predicted", "avg_neighbors_used"])
summary.to_csv(OUT / "runtime_summary.csv", index=False)
print(summary.round(3).to_string())

# ---- why is the measured saving smaller than the theoretical one? straight-line fit of time vs comparisons ----
x = per_target["users_compared"].values
y = per_target["similarity_seconds"].values
slope, intercept = np.polyfit(x, y, 1)
fit = slope * x + intercept
r2 = 1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()
yp = per_target["prediction_seconds"].values
slope_p, intercept_p = np.polyfit(x, yp, 1)
overhead = pd.DataFrame([["similarity stage", slope * 1e6, intercept, r2],
                         ["prediction stage", slope_p * 1e6, intercept_p, np.nan]],
                        columns=["stage", "microseconds_per_comparison", "fixed_seconds_per_target", "R2"])
overhead.to_csv(OUT / "runtime_cost_model.csv", index=False)
print(overhead.round(6).to_string())

# ---- offline preprocessing vs online prediction ----
kmeans_seconds = pd.read_csv(KMEANS / "kmeans_summary.csv").set_index("K")["kmeans_seconds"]
rows = []
global_per_target = (base_sim + base_pred) / len(targets)
for name, K in methods[1:]:
    part = per_target[per_target["method"] == name]
    online = (part["similarity_seconds"].sum() + part["prediction_seconds"].sum()) / len(targets)
    saving = global_per_target - online
    offline = kmeans_seconds[K]
    rows.append([K, offline, prepare_seconds, global_per_target, online, saving,
                 offline / saving if saving > 0 else np.nan])
offline = pd.DataFrame(rows, columns=["K", "kmeans_offline_seconds", "prepare_seconds", "global_online_seconds_per_target",
                                      "cluster_online_seconds_per_target", "saving_per_target_seconds",
                                      "break_even_number_of_targets"])
offline.to_csv(OUT / "offline_vs_online.csv", index=False)
print(offline.round(2).to_string())

# ---- plots ----
labels = [m[0].replace("cluster_", "") for m in methods[1:]]
xs = np.arange(len(labels))
plt.figure(figsize=(7.5, 4.5))
plt.bar(xs - 0.27, summary["theoretical_reduction_%"][1:], 0.27, label="theoretical (comparison count)")
plt.bar(xs, summary["measured_similarity_reduction_%"][1:], 0.27, label="measured, similarity stage")
plt.bar(xs + 0.27, summary["measured_total_reduction_%"][1:], 0.27, label="measured, similarity + prediction")
plt.xticks(xs, labels)
plt.title("Theoretical vs measured reduction compared with global CF")
plt.xlabel("Clustering configuration")
plt.ylabel("Reduction (%)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(OUT / "theory_vs_measured_reduction.png", dpi=150)
plt.close()

plt.figure(figsize=(7, 4.5))
plt.scatter(per_target["users_compared"], per_target["similarity_seconds"], s=14, label="one target user")
grid = np.linspace(0, x.max(), 50)
plt.plot(grid, slope * grid + intercept, color="red", label="straight-line fit")
plt.title("Similarity-stage time vs number of users compared")
plt.xlabel("Users compared with the target")
plt.ylabel("Seconds per target user")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "time_vs_comparisons.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(labels, summary["MAE"][1:], marker="o", color="tab:blue", label="MAE (clusters)")
ax.axhline(summary["MAE"][0], color="tab:blue", linestyle="--", label="MAE (global)")
ax.set_xlabel("Clustering configuration")
ax.set_ylabel("MAE")
ax2 = ax.twinx()
ax2.plot(labels, summary["coverage_%"][1:], marker="s", color="tab:orange", label="coverage (clusters)")
ax2.set_ylabel("Coverage (%)")
ax.set_title("Accuracy and coverage as K increases (strict clusters)")
lines = ax.get_legend_handles_labels()
lines2 = ax2.get_legend_handles_labels()
ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "accuracy_coverage_vs_K.png", dpi=150)
plt.close(fig)
