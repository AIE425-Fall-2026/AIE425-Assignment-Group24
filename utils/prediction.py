"""
AIE425 Assignment 1 - Group 24
Author: Ahmed Marwan Salman Hussien (222100171)   Track: C
File: utils/prediction.py - predicted ratings from the neighbors
Imported by the other scripts, not run on its own
"""

import numpy as np


def predict_raw(sims, ratings):
    # r_hat = sum(s * r) / sum(|s|)
    top = 0
    bottom = 0
    for s, r in zip(sims, ratings):
        top = top + s * r
        bottom = bottom + abs(s)
    if bottom == 0:
        return np.nan     # no usable neighbor -> no prediction
    return top / bottom


def predict_mean_centered(target_mean, sims, ratings, neighbor_means):
    # r_hat = mean_u + sum(s * (r - mean_v)) / sum(|s|),  mean_u = target_mean
    top = 0
    bottom = 0
    for s, r, mean_v in zip(sims, ratings, neighbor_means):
        top = top + s * (r - mean_v)
        bottom = bottom + abs(s)
    if bottom == 0:
        return np.nan
    return target_mean + top / bottom


def clip_rating(pred, low, high):
    # keep the prediction inside the rating scale
    if np.isnan(pred):
        return pred
    return min(max(pred, low), high)
