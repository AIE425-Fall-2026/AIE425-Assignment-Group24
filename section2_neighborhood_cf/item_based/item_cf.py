"""
AIE425 Assignment 1 - Group 24
Author: Wael Ahmed Mohamed Maamon Elzuhairy (222101888)   Track: D
File: section2_neighborhood_cf/item_based/item_cf.py - item-based CF engine (adjusted cosine, discounting, prediction)
Run from the project folder: python -m section2_neighborhood_cf.item_based.item_cf

Equations (Lecture 7 and 8):
  s_up = r_up - mean_u                      user-mean centering (mean over ALL ratings of user u in training)
  AdjCos(i, j) = sum_u s_ui * s_uj / ( sqrt(sum_u s_ui^2) * sqrt(sum_u s_uj^2) )
                 u runs only over the common raters of i and j (users who rated BOTH items)
  DF = min(n_common, beta) / beta           discount factor, DS = AdjCos * DF
  pred(u, t) = mean_u + sum_j DS(j, t) * s_uj / sum_j |DS(j, t)|
                 j = the (at most) k positively similar items to t that user u has rated
Missing ratings are never 0. A similarity is NaN (undefined) when two items have no common rater
or a zero denominator. Predictions are clipped to [1, 5].

Run this file to check the engine against the worked example of Lecture 7.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from utils import config
from utils.data_io import to_matrix
from utils.prediction import predict_mean_centered, clip_rating


def prepare_items(ratings):
    # sparse matrices needed for fast item-item similarity (only observed ratings are stored)
    R, users, books = to_matrix(ratings)            # users x books
    n_u = np.diff(R.indptr)                         # number of ratings of each user
    means = np.asarray(R.sum(axis=1)).ravel() / n_u  # mean over ALL ratings of the user

    C = R.copy()
    C.data = C.data - np.repeat(means, n_u)         # s_up = r_up - mean_u
    C2 = C.copy()
    C2.data = C2.data ** 2                          # s_up squared
    M = R.copy()
    M.data = np.ones_like(M.data)                   # 1 where a rating exists

    data = {}
    data["R"] = R
    data["users"] = users
    data["books"] = books
    data["means"] = means
    data["CT"] = C.T.tocsr()                        # books x users, centered ratings
    data["C2T"] = C2.T.tocsr()                      # books x users, squared centered ratings
    data["MT"] = M.T.tocsr()                        # books x users, 1 = rated
    return data


def item_similarities(data, i):
    # adjusted cosine between item i and EVERY other item, and the number of common raters
    CT = data["CT"]
    n_users = len(data["users"])

    row = CT[i]                                     # centered ratings of item i (sparse)
    mask = np.zeros(n_users)
    mask[row.indices] = 1.0                         # users who rated item i
    v = np.zeros(n_users)
    v[row.indices] = row.data                       # their centered ratings

    num = CT.dot(v)                                 # sum_u s_ui * s_uj  (zero where u did not rate j)
    n_common = data["MT"].dot(mask)                 # |U_i and U_j|
    den_j = np.sqrt(data["C2T"].dot(mask))          # sqrt(sum over common raters of s_uj^2)
    den_i = np.sqrt(data["MT"].dot(v * v))          # sqrt(sum over common raters of s_ui^2)

    sim = np.full(len(data["books"]), np.nan)       # NaN = undefined, never 0
    ok = (n_common > 0) & (den_i > 0) & (den_j > 0)
    sim[ok] = num[ok] / (den_i[ok] * den_j[ok])
    sim = np.clip(sim, -1, 1)                       # removes rounding noise like 1.0000000000000002
    sim[i] = np.nan                                 # an item is not its own neighbor
    return sim, n_common.astype(int)


def discounted(sim, n_common, beta):
    # DS = sim * min(n, beta) / beta ; beta = None means no discounting
    if beta is None:
        return sim
    return sim * np.minimum(n_common, beta) / beta


def best_positions(rated, score, n_common, k):
    # positions (in the user's rated list) of the k best POSITIVE items; ties: more common raters first
    s = score[rated]
    keep = np.where(~np.isnan(s) & (s > 0))[0]
    if len(keep) == 0:
        return keep
    s = np.round(s[keep], 10)
    order = np.lexsort((rated[keep], -n_common[rated[keep]], -s))
    return keep[order[:k]]


def top_items(sim, n_common, beta, k):
    # the k most similar items to one target item (positive scores only), as item indices
    score = discounted(sim, n_common, beta)
    all_items = np.arange(len(score))
    pos = best_positions(all_items, score, n_common, k)
    return all_items[pos]


def predict_pairs(data, pairs, beta, k, cache):
    # pairs: DataFrame [user, item, true] with ids ; cache: item index -> (sim, n_common)
    R = data["R"]
    users = data["users"]
    books = data["books"]
    rows = []
    for book_id, group in pairs.groupby("item"):
        i = int(np.searchsorted(books, book_id))
        if i not in cache:
            cache[i] = item_similarities(data, i)
        sim, n_common = cache[i]
        score = discounted(sim, n_common, beta)

        for user_id, true in zip(group["user"], group["true"]):
            u = int(np.searchsorted(users, user_id))
            start, end = R.indptr[u], R.indptr[u + 1]
            rated = R.indices[start:end]
            their_ratings = R.data[start:end]

            pos = best_positions(rated, score, n_common, k)
            chosen = rated[pos]
            weights = list(score[chosen])
            chosen_ratings = list(their_ratings[pos])
            mean_u = data["means"][u]

            pred = predict_mean_centered(mean_u, weights, chosen_ratings, [mean_u] * len(chosen))
            pred = clip_rating(pred, config.R_MIN, config.R_MAX)
            if len(chosen) > 0:
                avg_common = float(n_common[chosen].mean())
            else:
                avg_common = np.nan
            rows.append([user_id, book_id, true, pred, len(chosen), avg_common])

    return pd.DataFrame(rows, columns=["user", "item", "true", "pred", "n_used", "avg_common_raters"])


if __name__ == "__main__":
    # Lecture 7 worked example: 5 users x 6 items, pred(3,1) = 3 and pred(3,6) = 1
    # Note: the slide uses 4.67 as the mean of user 2, but (6+7+4+3+4)/5 = 4.8, so our similarities
    # differ slightly from the slide (0.735 instead of 0.755). The two predictions are the same.
    table = {1: [7, 6, 7, 4, 5, 4], 2: [6, 7, None, 4, 3, 4], 3: [None, 3, 3, 1, 1, None],
             4: [1, 2, 2, 3, 3, 4], 5: [1, None, 1, 2, 3, 3]}
    rows = []
    for u, values in table.items():
        for item, r in enumerate(values, start=1):
            if r is not None:
                rows.append([u, item, r])
    demo = prepare_items(pd.DataFrame(rows, columns=["user_id", "book_id", "rating"]))

    sim1, n1 = item_similarities(demo, 0)
    sim6, n6 = item_similarities(demo, 5)
    print("AdjCos(1, 2..6):", np.round(sim1[1:], 3), " slide (rounded mean of user 2): 0.755 0.912 -0.840 -0.846 -0.971")
    print("AdjCos(6, 1..5):", np.round(sim6[:5], 3), " slide: -0.857 -0.531 -0.912 0.823 0.716")

    wanted = pd.DataFrame({"user": [3, 3], "item": [1, 6], "true": [np.nan, np.nan]})
    out = predict_pairs(demo, wanted, None, 2, {})
    print(out[["user", "item", "pred", "n_used"]], " expected pred(3,1) = 3 and pred(3,6) = 1")
