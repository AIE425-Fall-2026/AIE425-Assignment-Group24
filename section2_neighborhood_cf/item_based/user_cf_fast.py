"""
AIE425 Assignment 1 - Group 24
Author: Mohamed Yasser Mohamed Hamdy Fares (222101451)   Track: D
File: section2_neighborhood_cf/item_based/user_cf_fast.py - the best user-based method (Section TWO Part 1) for many users at once
Imported by the other scripts, not run on its own

Same equations as section2_neighborhood_cf/user_based/user_cf.py (Ahmed, Track C):
    sim(u,v) = mean-centered cosine over co-rated books, means over ALL training ratings of each user (L06)
    DS       = sim x min(n_common, beta) / beta                                                     (L08)
    r_hat    = mean_u + sum DS (r_v - mean_v) / sum |DS| over the k best POSITIVE neighbors who rated the book,
               clipped to [1, 5]; ties broken like user_cf.top_k (score rounded to 10 decimals, more common books, lower id)
Only the arithmetic is vectorised (sparse matrix products) so the comparison over thousands of test pairs runs in
seconds. check_against_global() shows it reproduces Ahmed's global predictions.
"""

import numpy as np

from utils import config


def predict_pairs(m, pairs, beta, k, batch=64):
    # pairs: DataFrame with user, book. Returns arrays pred, n_used (NaN when no usable neighbor)
    S, B = m["S"], m["B"]
    S2T = S.multiply(S).T.tocsr()
    BT, ST = B.T.tocsr(), S.T.tocsr()
    user_ids = m["users"]
    preds = np.full(len(pairs), np.nan)
    used = np.zeros(len(pairs), dtype=int)
    upos = pairs["user"].map(m["user_pos"]).values
    bpos = pairs["book"].map(m["book_pos"]).values
    order = np.argsort(upos, kind="stable")
    uniq = np.unique(upos)
    for start in range(0, len(uniq), batch):
        U = uniq[start:start + batch]
        Su, Bu = S[U], B[U]
        num = (Su @ ST).toarray()                                  # sum c_ui c_vi over co-rated books
        nc = (Bu @ BT).toarray()                                   # number of co-rated books
        d1 = (Su.multiply(Su) @ BT).toarray()                      # sum c_ui^2 over co-rated books
        d2 = (Bu @ S2T).toarray()                                  # sum c_vi^2 over co-rated books
        with np.errstate(divide="ignore", invalid="ignore"):
            sim = num / (np.sqrt(d1) * np.sqrt(d2))
        sim[(nc == 0) | (d1 == 0) | (d2 == 0)] = np.nan            # undefined, never 0
        ds = sim * np.minimum(nc, beta) / beta
        for row, u in enumerate(U):
            ds[row, u] = np.nan                                    # never your own neighbor
            for idx in np.where(upos == u)[0]:
                b = bpos[idx]
                col = m["Bc"][:, b]
                raters = col.indices                               # users who rated the book in training
                score = ds[row, raters]
                ok = score > 0
                if not ok.any():
                    continue
                r, sc, n = raters[ok], score[ok], nc[row, raters[ok]]
                key = np.lexsort((user_ids[r], -n, -np.round(sc, 10)))[:k]
                r, sc = r[key], sc[key]
                rv = np.asarray(m["R"][r, b].todense()).ravel()
                p = m["means"][u] + (sc * (rv - m["means"][r])).sum() / np.abs(sc).sum()
                preds[idx] = min(max(p, config.R_MIN), config.R_MAX)
                used[idx] = len(r)
    return preds, used


def user_top_neighbors(m, user, beta, n=10):
    # the n users with the highest positive discounted mean-centered cosine (same ranking rule as user_cf.top_k)
    S, B = m["S"], m["B"]
    u = m["user_pos"][user]
    su, bu = S[u], B[u]
    num = (S @ su.T).toarray().ravel()
    nc = (B @ bu.T).toarray().ravel()
    d1 = (B @ su.multiply(su).T).toarray().ravel()
    d2 = (S.multiply(S) @ bu.T).toarray().ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = num / (np.sqrt(d1) * np.sqrt(d2))
    sim[(nc == 0) | (d1 == 0) | (d2 == 0)] = np.nan
    ds = sim * np.minimum(nc, beta) / beta
    ds[u] = np.nan
    ok = np.where(ds > 0)[0]
    key = np.lexsort((m["users"][ok], -nc[ok], -np.round(ds[ok], 10)))[:n]
    return set(m["users"][ok[key]])
