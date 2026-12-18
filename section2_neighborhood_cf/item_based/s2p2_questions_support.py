"""
AIE425 Assignment 1 - Group 24
Author: Wael Ahmed Mohamed Maamon Elzuhairy (222101888)   Track: D
File: section2_neighborhood_cf/item_based/s2p2_questions_support.py - numbers behind Q2.9-Q2.12
Run from the project folder: python -m section2_neighborhood_cf.item_based.s2p2_questions_support

Q2.9  why user-mean centering: item popularity vs user bias (how much of the rating variance is user bias)
Q2.10 two items with strongly positive adjusted cosine but very different average ratings (real examples)
Q2.11 item-based errors per user: stable on average but bad for particular users
Q2.12 item-based vs user-based: MAE together with coverage (see item_case2.py for the table)
Run s2p2_cs1_adjusted_cosine.py and item_case2.py first. Results go to results/s2_item/.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from utils import config
from utils.data_io import load_split
from section2_neighborhood_cf.item_based.item_cf import prepare_items, item_similarities

OUT = config.RESULTS_DIR / "s2_item"
train = load_split("train")
data = prepare_items(train)
target_books = pd.read_csv(OUT / "item_target_books.csv")

# ---- Q2.9: how much of the rating variation is explained by who rates, not what is rated ----
user_mean = train.groupby("user_id")["rating"].transform("mean")
item_mean = train.groupby("book_id")["rating"].transform("mean")
total_var = train["rating"].var(ddof=0)
resid_user = ((train["rating"] - user_mean) ** 2).mean()
resid_item = ((train["rating"] - item_mean) ** 2).mean()
user_bias = pd.DataFrame([["total variance of ratings", total_var],
                          ["variance left after removing each user's mean", resid_user],
                          ["variance left after removing each item's mean", resid_item],
                          ["share explained by user means (%)", (1 - resid_user / total_var) * 100],
                          ["share explained by item means (%)", (1 - resid_item / total_var) * 100]],
                         columns=["quantity", "value"])
user_bias.to_csv(OUT / "q2_9_user_bias.csv", index=False)
print(user_bias.round(3))

# ---- Q2.10: strongly similar items (adjusted cosine) whose average ratings differ a lot ----
book_mean = train.groupby("book_id")["rating"].mean()
rows = []
for b in target_books["book"]:
    i = int(np.searchsorted(data["books"], b))
    sim, n_common = item_similarities(data, i)
    ok = np.where((n_common >= 30) & (sim >= 0.5))[0]       # solid overlap, clearly positive similarity
    for j in ok:
        other = data["books"][j]
        rows.append([b, other, int(n_common[j]), sim[j], book_mean[b], book_mean[other],
                     abs(book_mean[b] - book_mean[other])])
examples = pd.DataFrame(rows, columns=["book_a", "book_b", "common_raters", "adjusted_cosine",
                                       "average_rating_a", "average_rating_b", "average_difference"])
examples = examples.sort_values("average_difference", ascending=False)
examples.head(10).to_csv(OUT / "q2_10_examples.csv", index=False)
print(examples.head(5).round(3).to_string())
print("pairs with common raters >= 30 and similarity >= 0.5:", len(examples),
      " of which the average ratings differ by at least 0.5:", int((examples["average_difference"] >= 0.5).sum()))

# ---- Q2.11: per-user error of item-based vs user-based predictions (same 662 pairs) ----
item_pred = pd.read_csv(OUT / "predictions_item_target_users.csv")
user_pred = pd.read_csv(config.RESULTS_DIR / "s2_user" / "cs3_predictions.csv")
user_pred = user_pred[user_pred["k"] == 40].rename(columns={"target": "user", "book": "item", "pred": "pred_user"})
both = item_pred.merge(user_pred[["user", "item", "activity", "pred_user"]], on=["user", "item"])
both["error_item"] = (both["pred"] - both["true"]).abs()
both["error_user"] = (both["pred_user"] - both["true"]).abs()
per_user = both.groupby(["user", "activity"]).agg(pairs=("true", "size"), MAE_item=("error_item", "mean"),
                                                  MAE_user=("error_user", "mean"),
                                                  user_rating_std=("true", lambda s: s.std(ddof=0))).reset_index()
per_user["item_minus_user"] = per_user["MAE_item"] - per_user["MAE_user"]
per_user = per_user.sort_values("item_minus_user", ascending=False)
per_user.to_csv(OUT / "q2_11_per_user_errors.csv", index=False)
print(per_user.head(5).round(3).to_string())
print("users where item-based is worse:", int((per_user["item_minus_user"] > 0).sum()), "of", len(per_user),
      "; spread of per-user MAE (std) item:", round(per_user["MAE_item"].std(), 3),
      "user:", round(per_user["MAE_user"].std(), 3))
