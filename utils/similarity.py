"""
AIE425 Assignment 1 - Group 24
Author: Ahmed Marwan Salman Hussien (222100171)   Track: C
File: utils/similarity.py - similarity measures between users
Imported by the other scripts, not run on its own
"""

import numpy as np


def raw_cosine(a, b):
    # cos(a, b) = sum(a * b) / (sqrt(sum a^2) * sqrt(sum b^2))
    # a and b are the rating vectors of 2 users, NaN = not rated
    # only the items rated by BOTH users are used
    both = ~np.isnan(a) & ~np.isnan(b)
    if both.sum() == 0:
        return np.nan

    x = a[both]
    y = b[both]
    bottom = np.sqrt(np.sum(x ** 2)) * np.sqrt(np.sum(y ** 2))
    if bottom == 0:
        return np.nan
    return np.sum(x * y) / bottom


def user_mean(ratings):
    # average of the items the user rated: total / count (NaN = not rated)
    total = 0
    count = 0
    for r in ratings:
        if not np.isnan(r):
            total = total + r
            count = count + 1
    return total / count


def mean_centered_cosine(a, b, mean_a=None, mean_b=None):
    # same as cosine, after subtracting each user's mean from their ratings
    # each user's mean is over ALL the items they rated
    # (the means can be given if they were already computed once)
    if mean_a is None:
        mean_a = user_mean(a)
    if mean_b is None:
        mean_b = user_mean(b)

    both = ~np.isnan(a) & ~np.isnan(b)
    if both.sum() == 0:
        return np.nan

    # subtract the mean, then the same cosine as before
    x = a[both] - mean_a
    y = b[both] - mean_b
    bottom = np.sqrt(np.sum(x ** 2)) * np.sqrt(np.sum(y ** 2))
    if bottom == 0:
        return np.nan
    return np.sum(x * y) / bottom


def pearson(a, b):
    # pearson(a, b) = sum((a - mean_a)(b - mean_b))
    #                 / (sqrt(sum (a - mean_a)^2) * sqrt(sum (b - mean_b)^2))
    # like mean-centered cosine, but the means use only the common items
    both = ~np.isnan(a) & ~np.isnan(b)
    if both.sum() == 0:
        return np.nan

    x = a[both]
    y = b[both]
    mean_a = user_mean(x)     # mean of user a on the common items
    mean_b = user_mean(y)     # mean of user b on the common items

    x = x - mean_a
    y = y - mean_b
    bottom = np.sqrt(np.sum(x ** 2)) * np.sqrt(np.sum(y ** 2))
    if bottom == 0:
        return np.nan
    return np.sum(x * y) / bottom


def count_common(a, b):
    # how many items both users rated
    both = ~np.isnan(a) & ~np.isnan(b)
    return int(both.sum())


def discount_factor(n_common, beta):
    # DF = min(n, beta) / beta
    return min(n_common, beta) / beta


def discounted_similarity(sim, n_common, beta):
    # DS = similarity x DF
    return sim * discount_factor(n_common, beta)
