"""
AIE425 Assignment 1 - Group 24
Author: Ahmed Marwan Salman Hussien (222100171)   Track: C
File: section2_neighborhood_cf/user_based/s2p1_cs3_neighborhood_size.py - Section 2 Part 1, case study 3: neighborhood size vs accuracy
Run from the project folder: python -m section2_neighborhood_cf.user_based.s2p1_cs3_neighborhood_size
"""

import json
import pandas as pd
from utils import config
from utils.data_io import load_split, load_targets
from utils.metrics import evaluate
from section2_neighborhood_cf.user_based.user_cf import prepare, add_discount, score_column
from section2_neighborhood_cf.user_based.user_cf import top_k, predict

out = config.RESULTS_DIR / "s2_user"
targets = load_targets()

# the best measure and beta from case study 2
with open(out / "best_beta.json") as f:
    best = json.load(f)["best_overall"]
measure = best["measure"]
beta = best["beta"]
column = score_column(measure, beta)


def run_predictions(data, sims, ratings):
    # predict the given ratings of the targets for every k
    rows = []
    for i in range(len(targets)):
        target = targets["user_id"][i]
        t_sims = sims[sims["target"] == target]
        mine = ratings[ratings["user_id"] == target]
        for book, actual in zip(mine["book_id"], mine["rating"]):
            for k in config.K_NEIGHBORS:
                pred, n_used = predict(data, t_sims, target, book, measure, column, k)
                rows.append([target, targets["activity"][i], book, actual, k, pred, n_used])
    return pd.DataFrame(rows, columns=["target", "activity", "book", "actual", "k", "pred", "n_used"])


def accuracy_table(preds):
    rows = []
    for k in config.K_NEIGHBORS:
        k_preds = preds[preds["k"] == k]
        result = evaluate(k_preds["actual"], k_preds["pred"])
        rows.append([k, result["MAE"], result["RMSE"], result["coverage"], result["n_predicted"],
                     k_preds["n_used"].mean()])
    return pd.DataFrame(rows, columns=["k", "MAE", "RMSE", "coverage_%", "n_predicted",
                                       "avg neighbors used"])


# Task 5 (part 1): choose k on VALIDATION
data_fit = prepare(load_split("train_fit"))
sims_fit = add_discount(pd.read_pickle(config.PROCESSED_DIR / "cs2_similarities_train_fit.pkl"), beta)
val_table = accuracy_table(run_predictions(data_fit, sims_fit, load_split("val")))
val_table.to_csv(out / "cs3_validation.csv", index=False)
print(val_table.round(3).to_string(index=False))

# lowest validation MAE wins (if equal: higher coverage, then the smaller k)
best_k = int(val_table.sort_values(["MAE", "coverage_%", "k"], ascending=[True, False, True])["k"].iloc[0])


# Tasks 1 and 2: every k on the test ratings
data = prepare(load_split("train"))
sims = add_discount(pd.read_pickle(config.PROCESSED_DIR / "cs1_similarities.pkl"), beta)
preds = run_predictions(data, sims, load_split("test"))
preds.to_csv(out / "cs3_predictions.csv", index=False)
test_table = accuracy_table(preds)
test_table.to_csv(out / "cs3_test_accuracy.csv", index=False)
print(test_table.round(3).to_string(index=False))


# Task 3: users whose error gets worse with more neighbors (k=5 -> k=40)
rows = []
for i in range(len(targets)):
    user_preds = preds[preds["target"] == targets["user_id"][i]]
    row = [targets["user_id"][i], targets["activity"][i]]
    for k in config.K_NEIGHBORS:
        k_preds = user_preds[user_preds["k"] == k]
        row.append(evaluate(k_preds["actual"], k_preds["pred"])["MAE"])
    rows.append(row)
columns = ["target", "activity"]
for k in config.K_NEIGHBORS:
    columns.append("MAE_k" + str(k))
per_user = pd.DataFrame(rows, columns=columns)
per_user["worse_with_more_k"] = per_user["MAE_k40"] > per_user["MAE_k5"]
per_user.to_csv(out / "cs3_per_user.csv", index=False)
print("users worse at k=40 than at k=5:", per_user["worse_with_more_k"].sum(), "of", len(per_user))


# Task 4: do more neighbors always bring more evidence?
# weight and common books of neighbors 1-5, 6-10, 11-20 and 21-40
bands = [(1, 5), (6, 10), (11, 20), (21, 40)]


def average(values):
    if len(values) == 0:
        return None
    return sum(values) / len(values)


test = load_split("test")
rows = []
for target in targets["user_id"]:
    t_sims = sims[sims["target"] == target]
    for book in test[test["user_id"] == target]["book_id"]:
        top = top_k(t_sims[t_sims["neighbor"].isin(data["raters_of"][book])], column, 40)
        weights = list(top[column])
        common = list(top["n_common"])
        row = [target, book, len(top)]
        for low, high in bands:
            row.append(average(weights[low - 1:high]))
            row.append(average(common[low - 1:high]))
        rows.append(row)
columns = ["target", "book", "neighbors available"]
for low, high in bands:
    columns.append("weight rank " + str(low) + "-" + str(high))
    columns.append("common books rank " + str(low) + "-" + str(high))
evidence = pd.DataFrame(rows, columns=columns)
evidence.to_csv(out / "cs3_evidence.csv", index=False)
print(evidence.drop(columns=["target", "book"]).mean().round(3).to_string())


# Task 5 (part 2): the recommended setting, used by the rest of the project
best_config = {"measure": measure, "beta": beta, "k": best_k}
with open(out / "best_config.json", "w") as f:
    json.dump(best_config, f, indent=2)
print("best_config:", best_config)

# global top-10 neighbors of every target with this setting (for Section 3 Part 2)
rows = []
for target in targets["user_id"]:
    top = top_k(sims[sims["target"] == target], column, 10)
    for r in range(len(top)):
        rows.append([target, r + 1, top["neighbor"].iloc[r], top["n_common"].iloc[r],
                     top[measure].iloc[r], top[column].iloc[r]])
global_top10 = pd.DataFrame(rows, columns=["target", "rank", "neighbor", "n_common",
                                           "similarity", "discounted_similarity"])
global_top10.to_csv(out / "global_top10.csv", index=False)
