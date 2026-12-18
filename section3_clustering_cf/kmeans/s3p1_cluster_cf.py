"""
AIE425 Assignment 1 - Group 24
Author: Ahmed Marwan Salman Hussien (222100171)   Track: C
File: section3_clustering_cf/kmeans/s3p1_cluster_cf.py - Section 3 Part 1, tasks 7-10: the clusters and user-based CF inside them
Run from the project folder: python -m section3_clustering_cf.kmeans.s3p1_cluster_cf
"""

import json
import time
import numpy as np
import pandas as pd
from utils import config
from utils.data_io import load_split, load_targets
from utils.metrics import evaluate
from section2_neighborhood_cf.user_based.user_cf import prepare, similarities, add_discount
from section2_neighborhood_cf.user_based.user_cf import score_column, predict

out = config.RESULTS_DIR / "s3_kmeans"
targets = load_targets()
train = load_split("train")
test = load_split("test")

# the same setting as global user-based CF (Section 2)
with open(config.RESULTS_DIR / "s2_user" / "best_config.json") as f:
    best = json.load(f)
measure = best["measure"]
beta = best["beta"]
k = best["k"]
column = score_column(measure, beta)

with open(out / "chosen_K.json") as f:
    chosen_K = json.load(f)["K"]


# Task 7: describe the clusters (rating behavior and activity)
features = pd.read_csv(out / "user_features.csv")
labels = pd.read_csv(out / ("clusters_K" + str(chosen_K) + ".csv"))
features = features.merge(labels, on="user_id")
features["n_ratings"] = np.exp(features["log_activity"]) - 1      # back from log(1 + n)


def level(z, low, middle, high):
    # z-score above 0.5 -> high, below -0.5 -> low
    if z > 0.5:
        return high
    if z < -0.5:
        return low
    return middle


rows = []
for c in range(chosen_K):
    group = features[features["cluster"] == c]
    description = (level(group["z_mean_rating"].mean(), "strict", "average", "generous") + " raters, "
                   + level(group["z_log_activity"].mean(), "low", "average", "high") + " activity, "
                   + level(group["z_rating_std"].mean(), "consistent", "normal", "varied") + " ratings")
    n_targets = targets["user_id"].isin(group["user_id"]).sum()
    rows.append([c, len(group), group["mean_rating"].mean(), group["n_ratings"].mean(),
                 group["n_ratings"].median(), group["rating_std"].mean(), n_targets, description])
profiles = pd.DataFrame(rows, columns=["cluster", "users", "mean_rating", "avg_n_ratings",
                                       "median_n_ratings", "rating_std", "target_users", "description"])
profiles.to_csv(out / "cluster_profiles.csv", index=False)
print(profiles.round(2).to_string(index=False))


# Task 8: mean-centered cosine user-based CF
def run_cf(data, target, activity, books, actuals, method):
    # similarities -> discount -> prediction of each test book, with the time of each part
    start = time.time()
    sims = add_discount(similarities(data, target), beta)
    sim_time = time.time() - start

    start = time.time()
    rows = []
    for book, actual in zip(books, actuals):
        pred, n_used = predict(data, sims, target, book, measure, column, k)
        rows.append([method, target, activity, book, actual, pred, n_used])
    pred_time = time.time() - start

    compared = len(data["users"]) - 1          # users the target is compared with
    return rows, sim_time, pred_time, compared


all_rows = []
times = []
prepare_seconds = {}        # building the data (offline part) of each method

# global: neighbors searched among ALL users
start = time.time()
data = prepare(train)
prepare_time = time.time() - start
for i in range(len(targets)):
    target = targets["user_id"][i]
    mine = test[test["user_id"] == target]
    rows, sim_time, pred_time, compared = run_cf(data, target, targets["activity"][i],
                                                 mine["book_id"], mine["rating"], "global")
    all_rows = all_rows + rows
    times.append(["global", target, compared, sim_time, pred_time])
prepare_seconds["global"] = prepare_time
print("global CF done")

# clustered: neighbors searched only among the users of the target's own cluster
for K in config.K_CLUSTERS:
    method = "cluster_K" + str(K)
    labels = pd.read_csv(out / ("clusters_K" + str(K) + ".csv"))
    cluster_of = dict(zip(labels["user_id"], labels["cluster"]))

    cluster_data = {}
    prepare_time = 0
    for i in range(len(targets)):
        target = targets["user_id"][i]
        c = cluster_of[target]

        # the training ratings of this cluster's users only (built once per cluster)
        if c not in cluster_data:
            start = time.time()
            members = labels[labels["cluster"] == c]["user_id"]
            cluster_data[c] = prepare(train[train["user_id"].isin(members)])
            prepare_time = prepare_time + time.time() - start

        mine = test[test["user_id"] == target]
        rows, sim_time, pred_time, compared = run_cf(cluster_data[c], target, targets["activity"][i],
                                                     mine["book_id"], mine["rating"], method)
        all_rows = all_rows + rows
        times.append([method, target, compared, sim_time, pred_time])
    prepare_seconds[method] = prepare_time
    print(method, "done")

preds = pd.DataFrame(all_rows, columns=["method", "target", "activity", "book", "actual", "pred", "n_used"])
preds.to_csv(out / "cluster_cf_predictions.csv", index=False)
times = pd.DataFrame(times, columns=["method", "target", "users_compared", "similarity_seconds",
                                     "prediction_seconds"])
times.to_csv(out / "cluster_cf_times.csv", index=False)


# Tasks 9 and 10: clustered vs global, MAE, RMSE, coverage and cost
global_pred = preds[preds["method"] == "global"]["pred"].values
rows = []
for method in preds["method"].unique():
    method_preds = preds[preds["method"] == method]
    result = evaluate(method_preds["actual"], method_preds["pred"])

    # the same comparison only on the test pairs that BOTH global and this method predicted
    both = ~np.isnan(method_preds["pred"].values) & ~np.isnan(global_pred)
    common = evaluate(method_preds["actual"].values[both], method_preds["pred"].values[both])

    method_times = times[times["method"] == method]
    rows.append([method, result["MAE"], result["RMSE"], result["coverage"], result["n_predicted"],
                 common["MAE"], both.sum(), method_preds["n_used"].mean(),
                 method_times["users_compared"].mean(), method_times["similarity_seconds"].sum(),
                 method_times["prediction_seconds"].sum(), prepare_seconds[method]])
accuracy = pd.DataFrame(rows, columns=["method", "MAE", "RMSE", "coverage_%", "n_predicted",
                                       "MAE_common_pairs", "n_common_pairs", "avg neighbors used",
                                       "avg users compared", "similarity_seconds", "prediction_seconds",
                                       "prepare_seconds"])
accuracy.to_csv(out / "cluster_cf_accuracy.csv", index=False)
print(accuracy.round(3).to_string(index=False))
