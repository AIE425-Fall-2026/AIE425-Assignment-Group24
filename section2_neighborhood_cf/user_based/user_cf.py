"""
AIE425 Assignment 1 - Group 24
Author: Ahmed Marwan Salman Hussien (222100171)   Track: C
File: section2_neighborhood_cf/user_based/user_cf.py - user-based CF functions used by case studies 2 and 3
Imported by the other scripts, not run on its own
"""

import numpy as np
import pandas as pd
from utils import config
from utils.data_io import to_matrix
from utils.similarity import raw_cosine, mean_centered_cosine, pearson
from utils.similarity import count_common, user_mean, discount_factor
from utils.prediction import predict_raw, predict_mean_centered, clip_rating

MEASURES = ["raw_cosine", "mean_centered_cosine", "pearson"]


def prepare(ratings):
    # everything we need from a set of ratings (train or train_fit)
    R, users, books = to_matrix(ratings)

    # each user's ratings:  user -> (book -> rating)
    user_ratings = {}
    for u, group in ratings.groupby("user_id"):
        user_ratings[u] = pd.Series(group["rating"].values.astype(float), index=group["book_id"].values)

    # each user's mean over ALL their ratings (for mean-centered cosine)
    means = {}
    for u in user_ratings:
        means[u] = user_mean(user_ratings[u].values)

    # the users who rated each book
    raters_of = {}
    for book, group in ratings.groupby("book_id"):
        raters_of[book] = set(group["user_id"])

    data = {}
    data["R"] = R
    data["users"] = users
    data["books"] = books
    data["user_ratings"] = user_ratings
    data["means"] = means
    data["raters_of"] = raters_of
    return data


def ratings_of(data, i):
    # books and ratings of user number i (row i of the matrix)
    R = data["R"]
    start = R.indptr[i]
    end = R.indptr[i + 1]
    return R.indices[start:end], R.data[start:end]


def similarities(data, target):
    # the 3 similarities between the target and every user who shares a book
    users = data["users"]
    t = np.searchsorted(users, target)
    t_books, t_ratings = ratings_of(data, t)

    # where each book sits in the target's list (-1 = target did not rate it)
    pos = np.full(len(data["books"]), -1)
    pos[t_books] = np.arange(len(t_books))

    rows = []
    for v in range(len(users)):
        if v == t:
            continue
        v_books, v_ratings = ratings_of(data, v)

        # v's ratings on the target's books, NaN = not rated
        b = np.full(len(t_books), np.nan)
        keep = pos[v_books] >= 0
        b[pos[v_books[keep]]] = v_ratings[keep]

        n = count_common(t_ratings, b)
        if n == 0:
            continue                            # no common books -> undefined

        mean_t = data["means"][target]
        mean_v = data["means"][users[v]]
        s1 = raw_cosine(t_ratings, b)
        s2 = mean_centered_cosine(t_ratings, b, mean_t, mean_v)
        s3 = pearson(t_ratings, b)
        rows.append([users[v], n, s1, s2, s3])

    return pd.DataFrame(rows, columns=["neighbor", "n_common"] + MEASURES)


def add_discount(sims, beta):
    # DF = min(n, beta) / beta  and  DS = similarity x DF
    factors = []
    for n in sims["n_common"]:
        factors.append(discount_factor(n, beta))
    factors = np.array(factors)

    for measure in MEASURES:
        sims[score_column(measure, beta)] = sims[measure] * factors
    return sims


def score_column(measure, beta):
    # column name: the plain similarity ("none") or the discounted one
    if beta == "none":
        return measure
    return measure + "_b" + str(beta)


def top_k(sims, column, k):
    # the k best POSITIVE neighbors (same score -> more common books first)
    # rounded so 1.0000000000000002 counts as 1.0
    positive = sims[sims[column] > 0].copy()
    positive["rank_score"] = positive[column].round(10)
    positive = positive.sort_values(["rank_score", "n_common", "neighbor"],
                                    ascending=[False, False, True])
    return positive.head(k)


def common_mean(data, target, v):
    # mean of neighbor v over the books v has in COMMON with the target (Pearson)
    t_books = data["user_ratings"][target].index
    v_ratings = data["user_ratings"][v]
    common = v_ratings[v_ratings.index.isin(t_books)]
    return user_mean(common.values)


def predict(data, t_sims, target, book, measure, column, k):
    # predicted rating of the target for one book
    # Step 1: the k best positive neighbors among the users who rated the book
    raters = data["raters_of"].get(book, set())
    candidates = t_sims[t_sims["neighbor"].isin(raters)]
    top = top_k(candidates, column, k)

    # Step 2: their weights (similarity) and their ratings of the book
    weights = []
    ratings = []
    for i in range(len(top)):
        v = top["neighbor"].iloc[i]
        weights.append(top[column].iloc[i])
        ratings.append(data["user_ratings"][v][book])

    # Step 3: the prediction formula of the measure
    if measure == "raw_cosine":
        pred = predict_raw(weights, ratings)
    else:
        neighbor_means = []
        for v in top["neighbor"]:
            if measure == "mean_centered_cosine":
                neighbor_means.append(data["means"][v])
            else:
                neighbor_means.append(common_mean(data, target, v))
        pred = predict_mean_centered(data["means"][target], weights, ratings, neighbor_means)

    # Step 4: keep it inside the rating scale 1-5
    pred = clip_rating(pred, config.R_MIN, config.R_MAX)
    return pred, len(top)
