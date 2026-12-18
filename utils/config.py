"""
AIE425 Assignment 1 - Group 24
Author: Ahmed Marwan Salman Hussien (222100171)   Track: C
File: utils/config.py - settings shared by all scripts (paths, seed, split sizes, parameter lists)
Imported by the other scripts, not run on its own
"""

from pathlib import Path

# paths are built from where this file sits, so the project runs on any machine
# (utils/config.py -> parent is utils/, parent of that is the project folder)
ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = ROOT / "dataset"
RAW_RATINGS = DATASET_DIR / "raw" / "ratings.csv"
PROCESSED_DIR = DATASET_DIR / "processed"
RESULTS_DIR = ROOT / "results"

# Goodbooks-10k, original source
DATASET_URL = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/ratings.csv"


# --- experiment protocol (spec 2.3) ---
SEED = 425
R_MIN, R_MAX = 1, 5          # rating scale, predictions get clipped to this

TEST_FRAC = 0.20             # 20% of each user's ratings go to test
VAL_FRAC = 0.20              # then 20% of what is left goes to validation

N_TARGET_USERS = 30
MIN_TRAIN_RATINGS = 20       # a target user needs at least 20 ratings in train
MIN_TEST_RATINGS = 10        # and at least 10 in test
N_TARGET_ITEMS = 20          # target books for the item-based part


# --- neighborhood CF (section 2) ---
TOP_N = 10
MIN_CORATED = 1              # no co-rated books -> similarity is undefined (NaN), not 0
BETAS = [5, 10, 20, 40]      # discount factor thresholds, DF = min(n, beta) / beta
K_NEIGHBORS = [5, 10, 20, 40]

# used until section 2 picks the best setting on validation
DEFAULT_CONFIG = {"measure": "mean_centered_cosine", "beta": 20, "k": 20}


# --- k-means (section 3) ---
K_CLUSTERS = [5, 10, 15, 20, 30, 50]
KMEANS_N_INIT = 10           # run with 10 random starts, keep the lowest SSE
KMEANS_MAX_ITER = 300
SILHOUETTE_SAMPLE = 5000     # silhouette on a fixed random sample of users
