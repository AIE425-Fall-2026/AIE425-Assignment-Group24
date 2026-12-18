"""
AIE425 Assignment 1 - Group 24
Author: Ahmed Marwan Salman Hussien (222100171)   Track: C
File: utils/data_io.py - load, clean and split the ratings, pick the target users
Run from the project folder: python -m utils.data_io
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from utils import config


def load_clean(path=config.RAW_RATINGS):
    ratings = pd.read_csv(path)
    n_before = len(ratings)

    # remove empty rows, ratings not in 1-5 and duplicates
    ratings = ratings.dropna()
    ratings = ratings[(ratings["rating"] >= config.R_MIN) & (ratings["rating"] <= config.R_MAX)]
    ratings = ratings.drop_duplicates(subset=["user_id", "book_id"], keep="last")
    ratings = ratings.reset_index(drop=True)

    print("rows loaded:", n_before)
    print("rows kept:", len(ratings))
    return ratings


def hold_out(ratings, frac, seed):
    # shuffle, then number the ratings of each user 0,1,2...
    shuffled = ratings.sample(frac=1, random_state=seed)
    position = shuffled.groupby("user_id").cumcount()
    user_size = shuffled.groupby("user_id")["user_id"].transform("size")

    # first 20% of each user go out
    is_out = position < (user_size * frac).round()

    # if a book has nothing left in train we keep it in train
    books_left = set(shuffled.loc[~is_out, "book_id"])
    is_out = is_out & shuffled["book_id"].isin(books_left)

    kept = shuffled[~is_out].sort_index()
    held = shuffled[is_out].sort_index()
    return kept, held


def make_split(ratings):
    train, test = hold_out(ratings, config.TEST_FRAC, config.SEED)
    # validation is taken from train only
    train_fit, val = hold_out(train, config.VAL_FRAC, config.SEED + 1)
    return train, train_fit, val, test


def pick_targets(train, test):
    counts = pd.DataFrame()
    counts["n_train"] = train.groupby("user_id").size()
    counts["n_test"] = test.groupby("user_id").size()
    counts = counts.fillna(0)  # count not a rating so 0 is ok here

    # need 20+ in train and 10+ in test
    qualified = counts[(counts["n_train"] >= config.MIN_TRAIN_RATINGS) &
                       (counts["n_test"] >= config.MIN_TEST_RATINGS)].copy()
    qualified["n_total"] = qualified["n_train"] + qualified["n_test"]

    # low / medium / high readers
    cut1 = qualified["n_total"].quantile(1 / 3)
    cut2 = qualified["n_total"].quantile(2 / 3)
    low = qualified[qualified["n_total"] <= cut1]
    medium = qualified[(qualified["n_total"] > cut1) & (qualified["n_total"] <= cut2)]
    high = qualified[qualified["n_total"] > cut2]

    print("users who qualify:", len(qualified))
    print("cut points:", cut1, cut2)
    print("group sizes:", len(low), len(medium), len(high))

    # 10 from each group
    n = config.N_TARGET_USERS // 3
    low_pick = low.sample(n, random_state=config.SEED)
    low_pick["activity"] = "low"
    medium_pick = medium.sample(n, random_state=config.SEED)
    medium_pick["activity"] = "medium"
    high_pick = high.sample(n, random_state=config.SEED)
    high_pick["activity"] = "high"

    targets = pd.concat([low_pick, medium_pick, high_pick])
    targets = targets.reset_index()
    return targets


def save_all(train, train_fit, val, test, targets):
    folder = config.PROCESSED_DIR
    folder.mkdir(parents=True, exist_ok=True)
    train.to_csv(folder / "train.csv", index=False)
    train_fit.to_csv(folder / "train_fit.csv", index=False)
    val.to_csv(folder / "val.csv", index=False)
    test.to_csv(folder / "test.csv", index=False)

    out = config.RESULTS_DIR / "common"
    out.mkdir(parents=True, exist_ok=True)
    targets.to_csv(out / "target_users.csv", index=False)

    # sizes of the split for the report
    total = len(train) + len(test)
    rows = []
    rows.append(["train", len(train), round(len(train) / total * 100, 2)])
    rows.append(["train_fit", len(train_fit), round(len(train_fit) / total * 100, 2)])
    rows.append(["val", len(val), round(len(val) / total * 100, 2)])
    rows.append(["test", len(test), round(len(test) / total * 100, 2)])
    summary = pd.DataFrame(rows, columns=["part", "ratings", "percent"])
    summary.to_csv(out / "split_summary.csv", index=False)

    print("files saved")


# other scripts read the saved files with these
def load_split(name):
    return pd.read_csv(config.PROCESSED_DIR / (name + ".csv"))


def load_targets():
    return pd.read_csv(config.RESULTS_DIR / "common" / "target_users.csv")


# spec 2.3 step 2: sparse user x book matrix
# only the observed ratings are stored, a missing rating is NOT a zero rating
def to_matrix(ratings):
    users = np.sort(ratings["user_id"].unique())
    books = np.sort(ratings["book_id"].unique())
    rows = np.searchsorted(users, ratings["user_id"].values)
    cols = np.searchsorted(books, ratings["book_id"].values)
    R = csr_matrix((ratings["rating"].values.astype(float), (rows, cols)),
                   shape=(len(users), len(books)))
    return R, users, books


if __name__ == "__main__":
    ratings = load_clean()
    train, train_fit, val, test = make_split(ratings)

    print("train:", len(train))
    print("train_fit:", len(train_fit))
    print("val:", len(val))
    print("test:", len(test))

    # check: test users and books must also be in train
    print("test users not in train:", len(set(test["user_id"]) - set(train["user_id"])))
    print("test books not in train:", len(set(test["book_id"]) - set(train["book_id"])))
    print("val books not in train_fit:", len(set(val["book_id"]) - set(train_fit["book_id"])))

    targets = pick_targets(train, test)
    print(targets)

    save_all(train, train_fit, val, test, targets)
