"""
AIE425 Assignment 1 - Group 24
Author: Wael Ahmed Mohamed Maamon Elzuhairy (222101888)   Track: D
File: section2_neighborhood_cf/item_based/s2p2_cs1_adjusted_cosine.py - item-based CF case study 1 (adjusted cosine, R5)
Run from the project folder: python -m section2_neighborhood_cf.item_based.s2p2_cs1_adjusted_cosine

What it does (spec Section 2 Part 2, case study 1):
  1. pick 20 target books: 10 frequently rated, 10 rarely rated (seed 425)
  2. adjusted cosine to every candidate book, top-10 similar books for each target book
  3. predictions for the eligible test pairs (no discounting, k = 40, same k as the best user-based method)
  4. comparison with the best user-based method (results/s2_user/cs3_predictions.csv, k = 40)
  5. the pairs where the two methods differ a lot, and what explains the difference
All numbers are saved in results/s2_item/.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from utils import config
from utils.data_io import load_split, load_targets
from utils.metrics import evaluate
from section2_neighborhood_cf.item_based.item_cf import prepare_items, item_similarities, top_items, predict_pairs

OUT = config.RESULTS_DIR / "s2_item"
OUT.mkdir(parents=True, exist_ok=True)

K = 40                  # neighborhood size of the best user-based configuration
CAP_PER_BOOK = 150      # at most 150 test pairs per target book (random, seed 425)
BIG = 0.5               # "differ a lot": the two predictions are at least 0.5 rating points apart

# ---- A. data: the full 80% training part, the 20% test part ----
train = load_split("train")
test = load_split("test")
targets = load_targets()
data = prepare_items(train)
cache = {}

# ---- B. 20 target books: 10 frequent (top 10% by training ratings), 10 rare (bottom 10%) ----
n_train = train.groupby("book_id").size()
n_test = test.groupby("book_id").size()
low_cut = n_train.quantile(0.10)
high_cut = n_train.quantile(0.90)
rare_pool = n_train[(n_train <= low_cut) & (n_test.reindex(n_train.index).fillna(0) >= 3)].index.values
freq_pool = n_train[n_train >= high_cut].index.values

rng = np.random.default_rng(config.SEED)
rare_books = np.sort(rng.choice(rare_pool, size=10, replace=False))
freq_books = np.sort(rng.choice(freq_pool, size=10, replace=False))
book_group = {}
for b in freq_books:
    book_group[b] = "frequent"
for b in rare_books:
    book_group[b] = "rare"

target_books = pd.DataFrame({"book": list(book_group.keys()), "group": list(book_group.values())})
target_books["train_ratings"] = n_train.reindex(target_books["book"]).values
target_books["test_ratings"] = n_test.reindex(target_books["book"]).values
target_books.to_csv(OUT / "item_target_books.csv", index=False)
print(target_books)
print("rare = at most", low_cut, "training ratings, frequent = at least", high_cut)

# ---- C. similarity to every candidate book and the top-10 similar books ----
top_rows = []
summary_rows = []
for b in target_books["book"]:
    i = int(np.searchsorted(data["books"], b))
    sim, n_common = item_similarities(data, i)
    cache[i] = (sim, n_common)
    defined = ~np.isnan(sim)
    best = top_items(sim, n_common, None, 10)
    for rank, j in enumerate(best, start=1):
        top_rows.append([b, book_group[b], rank, data["books"][j], int(n_common[j]), sim[j]])
    summary_rows.append([b, book_group[b], int(defined.sum()), int((sim > 0).sum()),
                         float(np.median(n_common[defined])), float(sim[best[0]]), int(n_common[best[0]])])

top10 = pd.DataFrame(top_rows, columns=["target_book", "group", "rank", "similar_book", "common_raters", "adjusted_cosine"])
top10.to_csv(OUT / "item_top10_similar_books.csv", index=False)
summary = pd.DataFrame(summary_rows, columns=["target_book", "group", "candidates_with_defined_similarity",
                                              "candidates_positive", "median_common_raters",
                                              "top1_similarity", "top1_common_raters"])
summary.to_csv(OUT / "item_target_book_summary.csv", index=False)
print(summary.round(3))

# ---- D. predictions ----
# D1: the 662 test pairs of the 30 target users (same pairs as the user-based methods)
user_pairs = test[test["user_id"].isin(targets["user_id"])]
user_pairs = user_pairs.rename(columns={"user_id": "user", "book_id": "item", "rating": "true"})
pred_users = predict_pairs(data, user_pairs, None, K, cache)
pred_users.to_csv(OUT / "predictions_item_target_users.csv", index=False)

# D2: test pairs of the 20 target books (at most 150 per book)
book_pairs = test[test["book_id"].isin(target_books["book"])]
book_pairs = book_pairs.sample(frac=1, random_state=config.SEED)   # shuffle with seed 425
book_pairs = book_pairs[book_pairs.groupby("book_id").cumcount() < CAP_PER_BOOK]
book_pairs = book_pairs.rename(columns={"user_id": "user", "book_id": "item", "rating": "true"})
pred_books = predict_pairs(data, book_pairs, None, K, cache)
pred_books["group"] = pred_books["item"].map(book_group)
pred_books.to_csv(OUT / "predictions_item_target_books.csv", index=False)

# ---- E. accuracy of the item-based method ----
rows = []
for name, frame in [("30 target users, all their test pairs", pred_users),
                    ("20 target books, all", pred_books),
                    ("20 target books, frequent", pred_books[pred_books["group"] == "frequent"]),
                    ("20 target books, rare", pred_books[pred_books["group"] == "rare"])]:
    r = evaluate(frame["true"].values, frame["pred"].values)
    rows.append([name, r["n_requested"], r["n_predicted"], r["coverage"], r["MAE"], r["RMSE"]])
accuracy = pd.DataFrame(rows, columns=["test pairs", "requested", "predicted", "coverage_%", "MAE", "RMSE"])
accuracy.to_csv(OUT / "item_cf_accuracy.csv", index=False)
print(accuracy.round(3))

# ---- F. item-based vs the best user-based method on the same test pairs ----
user_based = pd.read_csv(config.RESULTS_DIR / "s2_user" / "cs3_predictions.csv")
user_based = user_based[user_based["k"] == K].rename(
    columns={"target": "user", "book": "item", "pred": "pred_user", "n_used": "n_used_user"})
both = pred_users.merge(user_based[["user", "item", "activity", "pred_user", "n_used_user"]],
                        on=["user", "item"], how="outer", indicator=True)
print("pairs only in one of the two files:", int((both["_merge"] != "both").sum()))
both = both.rename(columns={"pred": "pred_item", "n_used": "n_used_item"})

common = both[both["pred_item"].notna() & both["pred_user"].notna()].copy()
rows = []
for name, truth, pred, n_req in [
        ("user-based (best config), all its pairs", both["true"], both["pred_user"], len(both)),
        ("item-based, all its pairs", both["true"], both["pred_item"], len(both)),
        ("user-based, common pairs only", common["true"], common["pred_user"], len(both)),
        ("item-based, common pairs only", common["true"], common["pred_item"], len(both))]:
    r = evaluate(truth.values, pred.values)
    covered = r["n_predicted"] / n_req * 100
    rows.append([name, n_req, r["n_predicted"], covered, r["MAE"], r["RMSE"]])
comparison = pd.DataFrame(rows, columns=["method / pairs", "requested", "predicted", "coverage_%", "MAE", "RMSE"])
comparison.to_csv(OUT / "item_vs_user_comparison.csv", index=False)
print(comparison.round(3))

# ---- G. pairs where the two methods differ a lot, and why ----
common["difference"] = common["pred_item"] - common["pred_user"]
common["abs_difference"] = common["difference"].abs()
common["error_item"] = (common["pred_item"] - common["true"]).abs()
common["error_user"] = (common["pred_user"] - common["true"]).abs()

user_mean = train.groupby("user_id")["rating"].mean()
user_std = train.groupby("user_id")["rating"].std(ddof=0)
user_n = train.groupby("user_id").size()
common["user_train_ratings"] = user_n.reindex(common["user"]).values
common["user_mean"] = user_mean.reindex(common["user"]).values
common["user_std"] = user_std.reindex(common["user"]).values
common["item_train_ratings"] = n_train.reindex(common["item"]).values

big = common[common["abs_difference"] >= BIG].sort_values("abs_difference", ascending=False)
big.to_csv(OUT / "item_vs_user_big_differences.csv", index=False)
print("difference quantiles (50/75/90/95/99%):", common["abs_difference"].quantile([.5, .75, .9, .95, .99]).round(2).tolist())
print("pairs with |item - user| >=", BIG, ":", len(big), "of", len(common))
print("in those pairs the item-based prediction is closer to the truth in",
      int((big["error_item"] < big["error_user"]).sum()), "and the user-based one in",
      int((big["error_user"] < big["error_item"]).sum()))

# which factor goes with the size of the difference?
factors = ["user_train_ratings", "user_mean", "user_std", "item_train_ratings",
           "n_used_item", "n_used_user", "avg_common_raters"]
rows = []
for f in factors:
    rows.append([f, common["abs_difference"].corr(common[f], method="spearman"),
                 big[f].mean(), common[common["abs_difference"] < BIG][f].mean()])
attribution = pd.DataFrame(rows, columns=["factor", "spearman_with_abs_difference",
                                          "mean_in_big_difference_pairs", "mean_in_other_pairs"])
attribution.to_csv(OUT / "item_vs_user_attribution.csv", index=False)
print(attribution.round(3))
