"""
AIE425 Assignment 1 - Group 24
Author: Ahmed Marwan Salman Hussien (222100171)   Track: D
File: section3_clustering_cf/complexity/s3p4_r9_final_comparison.py - Section THREE Part 4 (R9): the 4 configurations on the same 662 test pairs
Run from the project folder: python -m section3_clustering_cf.complexity.s3p4_r9_final_comparison


global user-based, global item-based, strict clustering and boundary-relaxed clustering.
Accuracy is on the same 662 test pairs for every method. Item-based is run here with the
setting chosen on validation in item-based Case study 2 (adjusted cosine, beta 40, k 5).
"""

import json
import time
import pandas as pd
from utils import config
from utils.data_io import load_split
from utils.metrics import evaluate
from section2_neighborhood_cf.item_based.item_cf import prepare_items, predict_pairs

R = config.RESULTS_DIR
out = R / "s3_final"
out.mkdir(parents=True, exist_ok=True)
GiB = 2 ** 30
m = 53424                       # users
n_books = 10000                 # books

# ---- user-based numbers already saved by the other parts ----
np_tab = pd.read_csv(R / "s3_neighbor_preservation" / "strict_vs_relaxed.csv").set_index("method")
run = pd.read_csv(R / "s3_complexity" / "runtime_summary.csv").set_index("method")
counts = pd.read_csv(R / "s3_complexity" / "comparison_counts_by_K.csv").set_index("K")
K = json.load(open(R / "s3_kmeans" / "chosen_K.json"))["K"]

# ---- global item-based on the same 662 pairs, timed ----
item_cfg = json.load(open(R / "s2_item_discount" / "best_item_config.json"))
pairs = pd.read_csv(R / "s2_user" / "cs3_predictions.csv")
pairs = pairs[pairs["k"] == 40][["target", "book", "actual"]]
pairs.columns = ["user", "item", "true"]
data = prepare_items(load_split("train"))
start = time.time()
pred = predict_pairs(data, pairs, item_cfg["beta"], item_cfg["k"], {})
item_seconds = time.time() - start
pred.to_csv(out / "item_predictions_662.csv", index=False)
item = evaluate(pred["true"], pred["pred"].where(pred["n_used"] > 0))
n_target_books = pairs["item"].nunique()

rows = [
    {"configuration": "Global user-based CF", "MAE": np_tab.loc["global", "MAE"], "RMSE": np_tab.loc["global", "RMSE"],
     "coverage_%": np_tab.loc["global", "coverage"], "compared_per_prediction": m - 1,
     "total_pairs": m * (m - 1) / 2, "similarity_seconds_30_targets": run.loc["global", "similarity_seconds"],
     "memory_GiB": m * m * 8 / GiB,
     "limitation": "slowest and largest similarity matrix; neighbors rest on few shared books"},
    {"configuration": "Global item-based CF", "MAE": item["MAE"], "RMSE": item["RMSE"],
     "coverage_%": item["coverage"], "compared_per_prediction": n_books - 1,
     "total_pairs": n_books * (n_books - 1) / 2, "similarity_seconds_30_targets": item_seconds,
     "memory_GiB": n_books * n_books * 8 / GiB,
     "limitation": f"higher RMSE; weak for rare books; time is for the {n_target_books} books of the test pairs"},
    {"configuration": f"Strict clustering, K = {K}", "MAE": np_tab.loc["strict", "MAE"], "RMSE": np_tab.loc["strict", "RMSE"],
     "coverage_%": np_tab.loc["strict", "coverage"], "compared_per_prediction": np_tab.loc["strict", "avg_users_compared"],
     "total_pairs": counts.loc[K, "C_cluster"], "similarity_seconds_30_targets": run.loc[f"cluster_K{K}", "similarity_seconds"],
     "memory_GiB": counts.loc[K, "dense_cluster_GiB"],
     "limitation": "keeps only 12.3% of the best neighbors; needs K-means offline"},
]
strict_sec = np_tab.loc["strict", "avg_similarity_seconds"]
for r in (2, 5):
    key = f"relaxed_r{r}"
    rows.append({"configuration": f"Relaxed clustering, K = {K}, r = {r}", "MAE": np_tab.loc[key, "MAE"],
                 "RMSE": np_tab.loc[key, "RMSE"], "coverage_%": np_tab.loc[key, "coverage"],
                 "compared_per_prediction": np_tab.loc[key, "avg_users_compared"],
                 "total_pairs": counts.loc[K, "C_cluster"],
                 # same ratio to strict as measured in Part 2, put on the scale of the Part 3 runtime run
                 "similarity_seconds_30_targets": run.loc[f"cluster_K{K}", "similarity_seconds"] * np_tab.loc[key, "avg_similarity_seconds"] / strict_sec,
                 "memory_GiB": counts.loc[K, "dense_cluster_GiB"],
                 "limitation": "searches 2 nearby clusters, so about 3 times the strict cost for almost the same MAE"})

table = pd.DataFrame(rows)
table["NP@10_%"] = [100.0, None, np_tab.loc["strict", "average_NP@10_%"], np_tab.loc["relaxed_r2", "average_NP@10_%"], np_tab.loc["relaxed_r5", "average_NP@10_%"]]
table.to_csv(out / "r9_final_comparison.csv", index=False)
pd.set_option("display.width", 250)
print(table.drop(columns="limitation").round(3).to_string(index=False))
