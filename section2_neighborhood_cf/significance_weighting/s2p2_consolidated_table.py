"""
AIE425 Assignment 1 - Group 24
Author: Ahmed Marwan Salman Hussien (222100171)   Track: D
File: section2_neighborhood_cf/significance_weighting/s2p2_consolidated_table.py - Section TWO deliverable: one table for all 4 measures with and without discounting
Run from the project folder: python -m section2_neighborhood_cf.significance_weighting.s2p2_consolidated_table


User-based rows come from Case study 2 and 3 of Part 1 (same 662 test pairs, k = 10).
Adjusted cosine is run here on the SAME 662 test pairs with the item engine, so all 4 measures are compared fairly.
"""

import time
import numpy as np
import pandas as pd
from utils import config
from utils.data_io import load_split
from utils.metrics import evaluate
from section2_neighborhood_cf.item_based.item_cf import prepare_items, predict_pairs

s2 = config.RESULTS_DIR / "s2_user"
out = config.RESULTS_DIR / "s2_consolidated"
out.mkdir(parents=True, exist_ok=True)
BETAS = [None] + list(config.BETAS)          # None means no discount
KS = config.K_NEIGHBORS                       # 5, 10, 20, 40

# ---- the 662 test pairs of the 30 target users ----
pairs = pd.read_csv(s2 / "cs3_predictions.csv")
pairs = pairs[pairs["k"] == 40][["target", "book", "actual"]]
pairs.columns = ["user", "item", "true"]
print("test pairs:", len(pairs))

# ---- adjusted cosine on the same pairs, every beta and k ----
data = prepare_items(load_split("train"))
cache = {}
rows = []
for beta in BETAS:
    for k in KS:
        start = time.time()
        pred = predict_pairs(data, pairs, beta, k, cache)
        sec = time.time() - start
        res = evaluate(pred["true"], pred["pred"].where(pred["n_used"] > 0))
        rows.append({"beta": "none" if beta is None else beta, "k": k, **res, "seconds": sec})
item = pd.DataFrame(rows)
item.to_csv(out / "adjusted_cosine_662_pairs.csv", index=False)
print(item.round(3).to_string(index=False))

# ---- the consolidated table: 4 measures x (no discount + 4 betas), k = 10 ----
user = pd.read_csv(s2 / "cs2_test_accuracy.csv")
val = pd.read_csv(s2 / "cs2_validation.csv")
rep = pd.read_csv(s2 / "cs2_replaced.csv")
for df in (user, val, rep):
    df["beta"] = df["beta"].astype(str)

table = user.merge(val[["measure", "beta", "MAE"]].rename(columns={"MAE": "val_MAE"}), on=["measure", "beta"])
table = table.merge(rep, on=["measure", "beta"], how="left")
table = table.rename(columns={"coverage_%": "coverage", "% neighbors replaced": "top10_replaced_%",
                              "avg common books of new top-10": "avg_common_top10"})
table["compared_per_target"] = 53423                  # every other user is a candidate
ac = item[item["k"] == 10].copy()
ac["measure"] = "adjusted_cosine"
ac["beta"] = ac["beta"].astype(str)
ac["compared_per_target"] = 9999                      # every other book is a candidate
cols = ["measure", "beta", "MAE", "RMSE", "coverage", "val_MAE", "top10_replaced_%", "avg_common_top10", "compared_per_target"]
table = pd.concat([table, ac], ignore_index=True)[cols]
table.to_csv(out / "consolidated_table.csv", index=False)

# ---- the recommendation: lowest validation MAE (coverage is 100% for all) ----
best = pd.read_csv(s2 / "cs3_validation.csv")
k_best = int(best.loc[best["MAE"].idxmin(), "k"])
b = val.loc[val["MAE"].idxmin()]
rec = pd.DataFrame([{"measure": b["measure"], "beta": b["beta"], "k": k_best,
                     "val_MAE": best["MAE"].min(),
                     "test_MAE": pd.read_csv(s2 / "cs3_test_accuracy.csv").set_index("k").loc[k_best, "MAE"]}])
rec.to_csv(out / "recommended_setting.csv", index=False)
print(table.round(3).to_string(index=False))
print(rec.round(3).to_string(index=False))
