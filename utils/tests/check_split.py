"""
AIE425 Assignment 1 - Group 24
Author: Ahmed Marwan Salman Hussien (222100171)   Track: C
File: utils/tests/check_split.py - checks the saved split and target users are correct
Run from the project folder: python -m utils.tests.check_split

run:  python -m utils.tests.check_split
"""

import pandas as pd
from utils import config
from utils.data_io import load_clean, make_split, load_split, load_targets

results = []


def check(name, ok, detail=""):
    if ok:
        status = "PASS"
    else:
        status = "FAIL"
    results.append([status, name, detail])
    print(status, "-", name, detail)


def keys(df):
    # one number per (user, book) pair so we can compare sets fast
    return set(df["user_id"].astype("int64") * 100000 + df["book_id"].astype("int64"))


ratings = load_clean()
train = load_split("train")
train_fit = load_split("train_fit")
val = load_split("val")
test = load_split("test")
targets = load_targets()

# 1: the split itself
k_all = keys(ratings)
k_train = keys(train)
k_test = keys(test)
k_fit = keys(train_fit)
k_val = keys(val)

check("train and test have no rating in common", len(k_train & k_test) == 0)
check("train + test = all ratings", (k_train | k_test) == k_all,
      f"({len(train)} + {len(test)} = {len(ratings)})")
check("train_fit and val have no rating in common", len(k_fit & k_val) == 0)
check("train_fit + val = train", (k_fit | k_val) == k_train)

check("test users all in train", set(test.user_id) <= set(train.user_id))
check("test books all in train", set(test.book_id) <= set(train.book_id))
check("val users all in train_fit", set(val.user_id) <= set(train_fit.user_id))
check("val books all in train_fit", set(val.book_id) <= set(train_fit.book_id))

in_range = True
no_missing = True
for part in [train, train_fit, val, test]:
    if not part["rating"].between(1, 5).all():
        in_range = False
    if part.isna().sum().sum() > 0:
        no_missing = False
check("all ratings between 1 and 5", in_range)
check("no missing values", no_missing)

# every user should have about 20% in test
n_all = ratings.groupby("user_id").size()
n_test = test.groupby("user_id").size().reindex(n_all.index, fill_value=0)
share = n_test / n_all
check("every user has 15-25% of ratings in test",
      share.between(0.15, 0.25).all(),
      f"(min {share.min():.3f}, mean {share.mean():.3f}, max {share.max():.3f})")
check("overall test share is 20%", abs(len(test) / len(ratings) - 0.20) < 0.001,
      f"({len(test) / len(ratings):.4f})")

# same seed -> same split again
train2, train_fit2, val2, test2 = make_split(ratings)
check("split is reproducible (seed 425)",
      keys(test2) == k_test and keys(val2) == k_val)

# 2: the target users
tr_count = train.groupby("user_id").size()
te_count = test.groupby("user_id").size()
real_train = tr_count.reindex(targets.user_id).values
real_test = te_count.reindex(targets.user_id).values

check("30 target users", len(targets) == 30)
check("no target user repeated", targets.user_id.nunique() == 30)
check("10 low, 10 medium, 10 high",
      (targets.activity.value_counts() == 10).all() and targets.activity.nunique() == 3)
check("every target has >= 20 train ratings (recounted)", (real_train >= 20).all(),
      f"(min {real_train.min()})")
check("every target has >= 10 test ratings (recounted)", (real_test >= 10).all(),
      f"(min {real_test.min()})")
check("saved counts match the files",
      (real_train == targets.n_train.values).all() and (real_test == targets.n_test.values).all())

low = targets[targets.activity == "low"].n_total
med = targets[targets.activity == "medium"].n_total
high = targets[targets.activity == "high"].n_total
check("groups are in order low < medium < high",
      low.max() <= med.min() and med.max() <= high.min(),
      f"(low {low.min()}-{low.max()}, medium {med.min()}-{med.max()}, high {high.min()}-{high.max()})")

# 3: one user by hand
u = targets.user_id.iloc[0]
print(f"\nhand check, user {u}:")
print("  ratings in raw file:", (ratings.user_id == u).sum())
print("  in train:", (train.user_id == u).sum(), " in test:", (test.user_id == u).sum())
print("  20% of", (ratings.user_id == u).sum(), "=", round(0.2 * (ratings.user_id == u).sum(), 1))

# save so we have proof in results/
out = config.RESULTS_DIR / "common" / "split_checks.csv"
pd.DataFrame(results, columns=["status", "check", "detail"]).to_csv(out, index=False)
n_fail = 0
for r in results:
    if r[0] == "FAIL":
        n_fail = n_fail + 1
print(f"\n{len(results) - n_fail} passed, {n_fail} failed  (saved to results/common/split_checks.csv)")
