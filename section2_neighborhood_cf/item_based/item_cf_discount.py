"""
AIE425 Assignment 1 - Group 24
Author: Mohamed Yasser Mohamed Hamdy Fares (222101451)   Track: D
File: section2_neighborhood_cf/item_based/item_cf_discount.py - item-item adjusted cosine, discounting and prediction (L07, L08)
Imported by the other scripts, not run on its own

Equations (L07):
    s_up            = r_up - mean_u                       (user-mean centering, mean over ALL training ratings of u)
    U(i, j)         = users who rated both i and j        (common raters)
    AdjCos(i, j)    = sum_{u in U(i,j)} s_ui s_uj / ( sqrt(sum_{u in U(i,j)} s_ui^2) * sqrt(sum_{u in U(i,j)} s_uj^2) )
    DF              = min(|U(i,j)|, beta) / beta,   DS = AdjCos x DF          (L08, significance weighting)
    r_hat(u, t)     = mean_u + sum_{j in Q(t,u)} DS(j,t) s_uj / sum_{j in Q(t,u)} |DS(j,t)|
    Q(t, u)         = the k items with the highest POSITIVE (discounted) similarity to t that u rated in training
No common raters, or a zero denominator, means the similarity is undefined (NaN), never 0.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp

from utils import config


def build(ratings):
    # sparse user x book matrices built once from a training set
    users = np.sort(ratings["user_id"].unique())
    books = np.sort(ratings["book_id"].unique())
    r = np.searchsorted(users, ratings["user_id"].values)
    c = np.searchsorted(books, ratings["book_id"].values)
    vals = ratings["rating"].values.astype(float)

    R = sp.csr_matrix((vals, (r, c)), shape=(len(users), len(books)))
    counts = np.diff(R.indptr)
    means = np.asarray(R.sum(axis=1)).ravel() / counts           # mean_u over all of u's training ratings

    S = R.copy()                                                  # s_up = r_up - mean_u, stored entries only
    S.data = S.data - np.repeat(means, counts)
    B = R.copy()
    B.data = np.ones_like(B.data)                                 # 1 = rated, missing stays missing

    return {"users": users, "books": books, "R": R, "S": S, "B": B,
            "S2": S.multiply(S).tocsc(), "Sc": S.tocsc(), "Bc": B.tocsc(), "means": means,
            "user_pos": {u: i for i, u in enumerate(users)}, "book_pos": {b: i for i, b in enumerate(books)}}


def item_similarities(m, target):
    # adjusted cosine between one target book and every other book, plus the number of common raters
    t = m["book_pos"][target]
    s_t = m["Sc"][:, t].toarray().ravel()                          # centered ratings of the target's raters (0 = not rated)
    b_t = m["Bc"][:, t].toarray().ravel()                          # 1 if the user rated the target

    n_common = m["Bc"].T @ b_t                                     # |U(t, j)|
    top = m["Sc"].T @ s_t                                          # sum s_ut s_uj over common raters
    den_j = m["S2"].T @ b_t                                        # sum s_uj^2 over common raters
    den_t = m["Bc"].T @ (s_t ** 2)                                 # sum s_ut^2 over common raters

    with np.errstate(divide="ignore", invalid="ignore"):
        sim = top / (np.sqrt(den_j) * np.sqrt(den_t))
    sim[(n_common == 0) | (den_j == 0) | (den_t == 0)] = np.nan    # undefined, not 0
    out = pd.DataFrame({"book": m["books"], "n_common": n_common.astype(int), "adj_cosine": sim})
    out = out[(out["book"] != target) & (out["n_common"] >= config.MIN_CORATED)]
    return out.reset_index(drop=True)


def discount(sims, beta):
    # DS = AdjCos x min(n, beta) / beta ; beta = "none" keeps the plain similarity
    if beta == "none":
        return sims["adj_cosine"].values
    return sims["adj_cosine"].values * np.minimum(sims["n_common"].values, beta) / beta


def top_items(sims, scores, k):
    # the k best POSITIVE items (same score -> more common raters first, then lower id)
    d = sims.assign(score=scores)
    d = d[d["score"] > 0].copy()
    d["rank_score"] = d["score"].round(10)
    d = d.sort_values(["rank_score", "n_common", "book"], ascending=[False, False, True])
    return d.head(k)


def predict(m, sims, scores, user, k):
    # item-based prediction of one user for the target book; NaN if no usable item
    u = m["user_pos"][user]
    row = m["S"].getrow(u)
    rated = dict(zip(m["books"][row.indices], row.data))         # book -> s_uj
    cand = sims[sims["book"].isin(rated.keys())]
    top = top_items(cand, scores[cand.index], k)
    if len(top) == 0:
        return np.nan, 0
    w = top["score"].values
    s = np.array([rated[b] for b in top["book"]])
    pred = m["means"][u] + (w * s).sum() / np.abs(w).sum()
    return min(max(pred, config.R_MIN), config.R_MAX), len(top)
