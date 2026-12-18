"""
AIE425 Assignment 1 - Group 24
Author: Mohamed Yasser Mohamed Hamdy Fares (222101451)   Track: B
File: section3_clustering_cf/neighbor_preservation/s3p2_missing_neighbors.py - S3 Part 2: the missing-neighbor problem
Run from the project folder: python -m section3_clustering_cf.neighbor_preservation.s3p2_missing_neighbors

Inputs (all made by Ahmed, Track C):
    results/s2_user/best_config.json          measure, beta, k used by global CF
    results/s2_user/global_top10.csv          global top-10 neighbors of each target (task 1)
    results/s3_kmeans/chosen_K.json           K chosen in S3 Part 1
    results/s3_kmeans/clusters_K*.csv         cluster of every user, for every K
    results/s3_kmeans/centroids_K{K}.csv      cluster centroids in z-score space
    results/s3_kmeans/cluster_cf_predictions.csv   global vs cluster-only test predictions

Conventions (same as global CF, so the comparison is fair):
    similarity  = mean-centered cosine, user means over ALL training ratings (L06)
    discount    = DS = sim x min(n_common, beta) / beta  (L08)
    prediction  = r_hat = mean_u + sum(DS (r_v - mean_v)) / sum(|DS|), k best POSITIVE
                  neighbors who rated the book, clipped to [1, 5]  (user_cf.predict)
    NP@10(u)    = |N10_global(u) ∩ C(u)| / 10, C(u) = users in u's cluster, u excluded
"""

import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import config
from utils.data_io import load_split, load_targets
from utils.kmeans import user_features, zscore, distance_matrix
from utils.metrics import evaluate, neighbor_preservation, average_np
from utils.similarity import mean_centered_cosine, count_common
from section2_neighborhood_cf.user_based.user_cf import (
    prepare, add_discount, predict, score_column, ratings_of,
)

# ---------- settings ----------
S2 = config.RESULTS_DIR / "s2_user"
KM = config.RESULTS_DIR / "s3_kmeans"
OUT = config.RESULTS_DIR / "s3_neighbor_preservation"
OUT.mkdir(parents=True, exist_ok=True)

best = json.loads((S2 / "best_config.json").read_text())
MEASURE, BETA, K_NEIGH = best["measure"], best["beta"], best["k"]      # mean_centered_cosine, 40, 40
K = json.loads((KM / "chosen_K.json").read_text())["K"]                 # 10
COL = score_column(MEASURE, BETA)                                        # discounted similarity column
TOP_N = config.TOP_N                                                     # 10 -> NP@10
N_LOWEST = 5
R_VALUES = [2, 5]          # boundary relaxation: at most r outside neighbors
N_SEARCH = 2               # ...searched only in the 2 clusters whose centroids are nearest to the target

targets = load_targets()
activity = targets.set_index("user_id")["activity"]
global_top = pd.read_csv(S2 / "global_top10.csv")
cluster_of = pd.read_csv(KM / f"clusters_K{K}.csv").set_index("user_id")["cluster"]
cluster_size = cluster_of.value_counts()
m = len(cluster_of)                                                      # all users


# ---------- Tasks 1-2: global top-10 neighbors and their clusters ----------
nb = global_top.copy()
nb["target_cluster"] = nb["target"].map(cluster_of)
nb["neighbor_cluster"] = nb["neighbor"].map(cluster_of)
nb["same_cluster"] = nb["target_cluster"] == nb["neighbor_cluster"]
nb.to_csv(OUT / "global_top10_with_clusters.csv", index=False)


# ---------- Tasks 3-4: NP@10 per target and the average ----------
def np_for_targets(cluster_map):
    # NP@10 for every target, given a user -> cluster mapping
    rows = []
    for t in targets["user_id"]:
        top = global_top[global_top["target"] == t].sort_values("rank")["neighbor"].tolist()
        members = set(cluster_map[cluster_map == cluster_map[t]].index) - {t}   # C(u), target excluded
        rows.append([t, len(top), neighbor_preservation(top, members)])
    return pd.DataFrame(rows, columns=["target", "n_reference", "NP@10_%"])


np_users = np_for_targets(cluster_of)
np_users["activity"] = np_users["target"].map(activity)
np_users["cluster"] = np_users["target"].map(cluster_of)
np_users["cluster_size"] = np_users["cluster"].map(cluster_size)
avg_np, n_excluded = average_np(np_users["NP@10_%"].values)

np_users.to_csv(OUT / "np_per_user.csv", index=False)
pd.DataFrame([{"K": K, "targets": len(np_users), "excluded_empty_reference": n_excluded,
               "average_NP@10_%": avg_np, "min_NP@10_%": np_users["NP@10_%"].min(),
               "max_NP@10_%": np_users["NP@10_%"].max(),
               "targets_NP_0": int((np_users["NP@10_%"] == 0).sum())}]
             ).to_csv(OUT / "np_summary.csv", index=False)
print(f"K={K}: average NP@10 = {avg_np:.2f}%  (excluded: {n_excluded})")

# NP@10 for every K (used for Q3.8: number of clusters vs excluded neighbors)
np_by_k = []
for k_c in config.K_CLUSTERS:
    cmap = pd.read_csv(KM / f"clusters_K{k_c}.csv").set_index("user_id")["cluster"]
    v = np_for_targets(cmap)["NP@10_%"]
    np_by_k.append({"K": k_c, "average_NP@10_%": v.mean(), "min": v.min(), "max": v.max(),
                    "targets_NP_0": int((v == 0).sum())})
pd.DataFrame(np_by_k).to_csv(OUT / "np_by_K.csv", index=False)


# ---------- Task 5: the 5 targets with the lowest NP@10 ----------
# ties are broken by user id so the choice is reproducible
lowest = np_users.sort_values(["NP@10_%", "target"]).head(N_LOWEST)
lowest.to_csv(OUT / "lowest_np_users.csv", index=False)


# ---------- Task 6: global vs cluster-restricted predictions for those 5 ----------
preds = pd.read_csv(KM / "cluster_cf_predictions.csv")
pg = preds[preds["method"] == "global"][["target", "book", "actual", "pred", "n_used"]]
pc = preds[preds["method"] == f"cluster_K{K}"][["target", "book", "pred", "n_used"]]
both = pg.merge(pc, on=["target", "book"], suffixes=("_global", "_cluster"))
both["abs_err_global"] = (both["actual"] - both["pred_global"]).abs()
both["abs_err_cluster"] = (both["actual"] - both["pred_cluster"]).abs()

both[both["target"].isin(lowest["target"])].to_csv(OUT / "lowest_np_predictions.csv", index=False)


def per_user_errors(df):
    # MAE / RMSE / coverage of global and cluster CF for each target
    rows = []
    for t, g in df.groupby("target"):
        eg = evaluate(g["actual"].values, g["pred_global"].values)
        ec = evaluate(g["actual"].values, g["pred_cluster"].values)
        rows.append({"target": t, "test_pairs": len(g),
                     "MAE_global": eg["MAE"], "MAE_cluster": ec["MAE"],
                     "RMSE_global": eg["RMSE"], "RMSE_cluster": ec["RMSE"],
                     "coverage_global_%": eg["coverage"], "coverage_cluster_%": ec["coverage"]})
    out = pd.DataFrame(rows)
    out["MAE_change"] = out["MAE_cluster"] - out["MAE_global"]          # > 0: clustering hurt
    return out


errors = per_user_errors(both).merge(np_users[["target", "NP@10_%", "activity"]], on="target")
errors.to_csv(OUT / "np_vs_error_all_targets.csv", index=False)
errors[errors["target"].isin(lowest["target"])].sort_values("NP@10_%").to_csv(
    OUT / "lowest_np_errors.csv", index=False)


# ---------- Task 7: is low NP associated with larger prediction error? ----------
pearson_r = errors["NP@10_%"].corr(errors["MAE_change"])
spearman_r = errors["NP@10_%"].rank().corr(errors["MAE_change"].rank())    # Pearson on ranks
low_half = errors["NP@10_%"] <= errors["NP@10_%"].median()
pd.DataFrame([{
    "pearson_NP_vs_MAE_change": pearson_r,
    "spearman_NP_vs_MAE_change": spearman_r,
    "mean_MAE_change_low_NP_half": errors.loc[low_half, "MAE_change"].mean(),
    "mean_MAE_change_high_NP_half": errors.loc[~low_half, "MAE_change"].mean(),
    "mean_MAE_change_lowest5": errors[errors["target"].isin(lowest["target"])]["MAE_change"].mean(),
}]).to_csv(OUT / "np_error_correlation.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(errors["NP@10_%"], errors["MAE_change"], color="tab:blue", label="target user")
low5 = errors[errors["target"].isin(lowest["target"])]
ax.scatter(low5["NP@10_%"], low5["MAE_change"], color="red", label=f"{N_LOWEST} lowest NP@10")
ax.axhline(0, color="black", linestyle="--", linewidth=1)
ax.set_title(f"Neighbor preservation vs change in MAE (cluster K={K} minus global), 30 targets")
ax.set_xlabel("NP@10 (%)")
ax.set_ylabel("MAE cluster − MAE global (above 0 = clustering hurt)")
ax.legend()
fig.savefig(OUT / "np_vs_mae_change.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"NP vs MAE change: Pearson {pearson_r:.3f}, Spearman {spearman_r:.3f}")


# ---------- Tasks 8-9: boundary relaxation vs strict clustering ----------
# Strict:  candidates = the target's own cluster.
# Relaxed: own cluster + at most r of the most similar users (positive discounted similarity)
#          from OUTSIDE it. To keep the search cheap we only look in the N_SEARCH clusters whose
#          centroids are nearest to the target's own feature vector (training features, z-score).
#          Every similarity computed in those clusters is counted as cross-cluster search cost.
data = prepare(load_split("train"))
test = load_split("test")

X, feat_users = user_features(load_split("train"))
Z, _, _ = zscore(X)
z_of = dict(zip(feat_users, Z))
cent = pd.read_csv(KM / f"centroids_K{K}.csv").sort_values("cluster")
C = cent[["z_mean_rating", "z_log_activity", "z_rating_std"]].values


def similarities_among(t, candidates):
    # same calculation as user_cf.similarities, but only for the given candidate users
    users = data["users"]
    ti = np.searchsorted(users, t)
    t_books, t_ratings = ratings_of(data, ti)
    pos = np.full(len(data["books"]), -1)
    pos[t_books] = np.arange(len(t_books))
    rows = []
    for v in candidates:
        vi = np.searchsorted(users, v)
        v_books, v_ratings = ratings_of(data, vi)
        b = np.full(len(t_books), np.nan)
        keep = pos[v_books] >= 0
        b[pos[v_books[keep]]] = v_ratings[keep]
        n = count_common(t_ratings, b)
        if n == 0:
            continue                                   # no common books -> undefined, not 0
        s = mean_centered_cosine(t_ratings, b, data["means"][t], data["means"][v])
        rows.append([v, n, s])
    sims = pd.DataFrame(rows, columns=["neighbor", "n_common", MEASURE])
    sims["raw_cosine"] = np.nan                        # add_discount expects all 3 measure columns
    sims["pearson"] = np.nan
    return add_discount(sims, BETA)


rows_pred, rows_cost, rows_np, rows_q35 = [], [], [], []
for t in targets["user_id"]:
    own = cluster_of[t]
    members = cluster_of[cluster_of == own].index.difference([t])
    d = distance_matrix(z_of[t].reshape(1, -1), C)[0]
    nearest = [c for c in np.argsort(d) if c != own][:N_SEARCH]
    outside = cluster_of[cluster_of.isin(nearest)].index

    t0 = time.time()
    s_in = similarities_among(t, members)
    sec_strict = time.time() - t0
    t0 = time.time()
    s_out = similarities_among(t, outside)
    sec_search = time.time() - t0
    s_out_pos = s_out[s_out[COL] > 0].sort_values([COL, "n_common", "neighbor"], ascending=[False, False, True])

    # Q3.5 evidence: best user inside the cluster vs best user in the whole dataset
    best_in = s_in.sort_values(COL, ascending=False).iloc[0]
    g_t = global_top[global_top["target"] == t].sort_values("rank").iloc[0]
    rows_q35.append([t, own, g_t["neighbor"], cluster_of[g_t["neighbor"]], g_t["discounted_similarity"], g_t["n_common"],
                     best_in["neighbor"], best_in[COL], best_in["n_common"],
                     int((s_in[MEASURE] < 0).sum()), len(s_in)])

    t_test = test[test["user_id"] == t]
    top10 = global_top[global_top["target"] == t]["neighbor"].tolist()
    for r in [0] + R_VALUES:
        pool = pd.concat([s_in, s_out_pos.head(r)]) if r > 0 else s_in
        method = "strict" if r == 0 else f"relaxed_r{r}"
        t0 = time.time()
        for book, actual in zip(t_test["book_id"], t_test["rating"]):
            pred, n_used = predict(data, pool, t, book, MEASURE, COL, K_NEIGH)
            rows_pred.append([method, t, book, actual, pred, n_used])
        sec_pred = time.time() - t0
        compared = len(members) + (len(outside) if r > 0 else 0)
        rows_cost.append([method, t, compared, sec_strict + (sec_search if r > 0 else 0), sec_pred])
        rows_np.append([method, t, neighbor_preservation(top10, set(pool["neighbor"]))])

pred_df = pd.DataFrame(rows_pred, columns=["method", "target", "book", "actual", "pred", "n_used"])
cost_df = pd.DataFrame(rows_cost, columns=["method", "target", "users_compared", "similarity_seconds", "prediction_seconds"])
np_df = pd.DataFrame(rows_np, columns=["method", "target", "NP@10_%"])
pred_df.to_csv(OUT / "relaxation_predictions.csv", index=False)
pd.DataFrame(rows_q35, columns=["target", "target_cluster", "best_global_neighbor", "its_cluster", "best_global_DS",
                                "best_global_n_common", "best_in_cluster_neighbor", "best_in_cluster_DS",
                                "best_in_cluster_n_common", "in_cluster_negative_sim", "in_cluster_with_common_books"]
             ).to_csv(OUT / "q35_in_cluster_vs_global.csv", index=False)
cost_df.to_csv(OUT / "relaxation_costs.csv", index=False)
np_df.to_csv(OUT / "relaxation_np.csv", index=False)

# sanity check: strict must reproduce Ahmed's cluster-only predictions
check = pred_df[pred_df["method"] == "strict"].merge(pc, on=["target", "book"], suffixes=("", "_ahmed"))
max_diff = (check["pred"] - check["pred_ahmed"]).abs().max()
print(f"strict vs Ahmed's cluster_K{K} predictions: max difference {max_diff:.2e}")

# global CF reference (Ahmed's run, same test pairs)
summary = []
eg = evaluate(both["actual"].values, both["pred_global"].values)
summary.append({"method": "global", **eg, "avg_users_compared": m - 1,
                "avg_similarity_seconds": np.nan, "avg_prediction_seconds": np.nan,
                "average_NP@10_%": 100.0})
common = None
for method, g in pred_df.groupby("method", sort=False):
    e = evaluate(g["actual"].values, g["pred"].values)
    c = cost_df[cost_df["method"] == method]
    summary.append({"method": method, **e,
                    "avg_users_compared": c["users_compared"].mean(),
                    "avg_similarity_seconds": c["similarity_seconds"].mean(),
                    "avg_prediction_seconds": c["prediction_seconds"].mean(),
                    "average_NP@10_%": np_df[np_df["method"] == method]["NP@10_%"].mean()})
    ok = g.dropna(subset=["pred"])[["target", "book"]]
    common = ok if common is None else common.merge(ok, on=["target", "book"])
summary = pd.DataFrame(summary)
summary["comparison_reduction_vs_global_%"] = (1 - summary["avg_users_compared"] / (m - 1)) * 100

# MAE on the pairs every method predicted (spec §7.4: reported separately)
common = common.merge(both[["target", "book", "pred_global", "actual"]], on=["target", "book"])
mae_common = {"global": (common["actual"] - common["pred_global"]).abs().mean()}
for method, g in pred_df.groupby("method", sort=False):
    gg = g.merge(common[["target", "book"]], on=["target", "book"])
    mae_common[method] = (gg["actual"] - gg["pred"]).abs().mean()
summary["MAE_common_pairs"] = summary["method"].map(mae_common)
summary["n_common_pairs"] = len(common)
summary.to_csv(OUT / "strict_vs_relaxed.csv", index=False)
print(summary[["method", "MAE", "RMSE", "coverage", "avg_users_compared", "average_NP@10_%"]].round(4).to_string(index=False))

# lowest-NP users: do the relaxed versions help them?
low_rel = []
for method, g in pred_df[pred_df["target"].isin(lowest["target"])].groupby(["method", "target"], sort=False):
    e = evaluate(g["actual"].values, g["pred"].values)
    low_rel.append({"method": method[0], "target": method[1], "MAE": e["MAE"], "coverage": e["coverage"]})
pd.DataFrame(low_rel).to_csv(OUT / "lowest_np_relaxation.csv", index=False)
print("files saved to", OUT)
