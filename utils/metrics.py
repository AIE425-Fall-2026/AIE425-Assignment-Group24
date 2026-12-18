"""
AIE425 Assignment 1 - Group 24
Author: Ahmed Marwan Salman Hussien (222100171)   Track: C
File: utils/metrics.py - MAE, RMSE, NMAE, coverage and neighborhood preservation
Imported by the other scripts, not run on its own
"""

import math
import numpy as np


def evaluate(actual, predicted):
    # MAE = (1/N) sum |r - r_hat|      RMSE = sqrt((1/N) sum (r - r_hat)^2)
    # coverage = |P| / |E| x 100
    # r_hat = NaN means no prediction: it is left out of MAE and RMSE
    abs_total = 0
    sq_total = 0
    P = 0                     # successful predictions
    for r, r_hat in zip(actual, predicted):
        if np.isnan(r_hat):
            continue
        abs_total = abs_total + abs(r - r_hat)
        sq_total = sq_total + (r - r_hat) ** 2
        P = P + 1

    E = len(actual)           # requested predictions
    N = P                     # MAE and RMSE use only the predicted pairs
    if N == 0:
        mae = np.nan
        rmse = np.nan
    else:
        mae = abs_total / N
        rmse = math.sqrt(sq_total / N)
    coverage = P / E * 100

    return {"MAE": mae, "RMSE": rmse, "coverage": coverage,
            "n_predicted": P, "n_requested": E}


def nmae(mae, r_min, r_max):
    # NMAE = MAE / (r_max - r_min)
    return mae / (r_max - r_min)


def neighbor_preservation(global_top, cluster_top):
    # NP = |global top-k found in the cluster| / |global top-k| x 100
    if len(global_top) == 0:
        return np.nan         # empty reference neighborhood -> excluded
    kept = 0
    for v in global_top:
        if v in cluster_top:
            kept = kept + 1
    return kept / len(global_top) * 100


def average_np(np_values):
    # average NP over the target users, skipping the excluded (NaN) ones
    total = 0
    count = 0
    excluded = 0
    for x in np_values:
        if np.isnan(x):
            excluded = excluded + 1
        else:
            total = total + x
            count = count + 1
    if count == 0:
        return np.nan, excluded
    return total / count, excluded
