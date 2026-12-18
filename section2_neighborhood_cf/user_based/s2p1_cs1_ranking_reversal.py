"""
AIE425 Assignment 1 - Group 24
Author: Ahmed Marwan Salman Hussien (222100171)   Track: C
File: section2_neighborhood_cf/user_based/s2p1_cs1_ranking_reversal.py - Section 2 Part 1, case study 1: similarity ranking reversal
Run from the project folder: python -m section2_neighborhood_cf.user_based.s2p1_cs1_ranking_reversal
"""

import pandas as pd
from utils import config
from utils.data_io import load_split, load_targets
from utils.metrics import evaluate
from utils.similarity import user_mean, raw_cosine, mean_centered_cosine, pearson
from section2_neighborhood_cf.user_based.user_cf import prepare, similarities, top_k, predict, MEASURES

K = 10
out = config.RESULTS_DIR / "s2_user"
out.mkdir(parents=True, exist_ok=True)

targets = load_targets()
train = load_split("train")
test = load_split("test")
data = prepare(train)


# Tasks 1 and 2: the 3 similarities of every target with every other user
path = config.PROCESSED_DIR / "cs1_similarities.pkl"
if path.exists():
    sims = pd.read_pickle(path)
else:
    parts = []
    for target in targets["user_id"]:
        target_sims = similarities(data, target)
        target_sims.insert(0, "target", target)
        parts.append(target_sims)
        print("similarities of", target, "done")
    sims = pd.concat(parts)
    sims.to_pickle(path)          # big file, kept out of results/


# Task 3: top-10 positive neighbors for each measure
rows = []
for i in range(len(targets)):
    target = targets["user_id"][i]
    t_sims = sims[sims["target"] == target]
    for measure in MEASURES:
        top = top_k(t_sims, measure, K)
        for r in range(len(top)):
            rows.append([target, targets["activity"][i], measure, r + 1,
                         top["neighbor"].iloc[r], top["n_common"].iloc[r], top[measure].iloc[r]])
top10 = pd.DataFrame(rows, columns=["target", "activity", "measure", "rank",
                                    "neighbor", "n_common", "similarity"])
top10.to_csv(out / "cs1_top10.csv", index=False)


# Task 4: targets whose top-10 changes the most between measures
pairs = [("raw_cosine", "mean_centered_cosine"), ("raw_cosine", "pearson"),
         ("mean_centered_cosine", "pearson")]

rows = []
for i in range(len(targets)):
    target = targets["user_id"][i]
    mine = top10[top10["target"] == target]
    row = [target, targets["activity"][i]]
    total = 0
    for a, b in pairs:
        top_a = set(mine[mine["measure"] == a]["neighbor"])
        top_b = set(mine[mine["measure"] == b]["neighbor"])
        shared = len(top_a & top_b)
        row.append(shared)
        total = total + shared
    row.append(total / len(pairs))
    rows.append(row)
overlap = pd.DataFrame(rows, columns=["target", "activity", "shared_raw_and_mean_centered",
                                      "shared_raw_and_pearson", "shared_mean_centered_and_pearson",
                                      "avg_shared"])
overlap = overlap.sort_values(["avg_shared", "target"])
overlap.to_csv(out / "cs1_overlap.csv", index=False)
print(overlap.to_string(index=False))


def full_rank(target, measure, neighbor):
    # rank of a neighbor in the full list of a measure
    ranked = top_k(sims[sims["target"] == target], measure, len(sims))
    order = list(ranked["neighbor"])
    if neighbor not in order:
        return "not positive"
    return order.index(neighbor) + 1


# the 5 targets with the fewest shared neighbors:
# where does the #1 neighbor of each measure rank in the other measures?
rows = []
for target in overlap["target"].head(5):
    mine = top10[top10["target"] == target]
    for measure in MEASURES:
        first = mine[(mine["measure"] == measure) & (mine["rank"] == 1)].iloc[0]
        row = [target, measure, first["neighbor"], first["n_common"]]
        for other in MEASURES:
            row.append(full_rank(target, other, first["neighbor"]))
        rows.append(row)
reversals = pd.DataFrame(rows, columns=["target", "top1_of", "neighbor", "n_common",
                                        "rank_raw", "rank_mean_centered", "rank_pearson"])
reversals.to_csv(out / "cs1_reversals.csv", index=False)
print(reversals.to_string(index=False))


# Task 5: two cases in detail
def show_pair(target, neighbor):
    t_all = data["user_ratings"][target]
    v_all = data["user_ratings"][neighbor]
    common = sorted(set(t_all.index) & set(v_all.index))
    a = t_all[common].values
    b = v_all[common].values

    t_mean = data["means"][target]          # mean over ALL books (mean-centered cosine)
    v_mean = data["means"][neighbor]
    a_mean = user_mean(a)                   # mean over COMMON books (Pearson)
    b_mean = user_mean(b)

    table = pd.DataFrame({"target": target, "neighbor": neighbor, "book": common,
                          "r_target": a, "r_neighbor": b,
                          "target_centered": a - t_mean, "neighbor_centered": b - v_mean,
                          "target_centered_common": a - a_mean,
                          "neighbor_centered_common": b - b_mean})
    print("\ntarget", target, "vs", neighbor, "| common books:", len(common))
    print("means over all books:", round(t_mean, 2), round(v_mean, 2),
          "| over common books:", round(a_mean, 2), round(b_mean, 2))
    print(table.drop(columns=["target", "neighbor"]).round(2).to_string(index=False))
    print("raw cosine:", round(raw_cosine(a, b), 4),
          "| mean-centered cosine:", round(mean_centered_cosine(a, b, t_mean, v_mean), 4),
          "| pearson:", round(pearson(a, b), 4))
    return table


case_a = show_pair(6934, 37939)     # +1 / -1 / undefined from the same ratings
case_b = show_pair(44499, 39180)    # raw cosine 0.95 but Pearson -1
pd.concat([case_a, case_b]).to_csv(out / "cs1_cases.csv", index=False)


# Tasks 6 and 7: predict the test ratings, then MAE, RMSE and coverage
rows = []
for i in range(len(targets)):
    target = targets["user_id"][i]
    t_sims = sims[sims["target"] == target]
    t_test = test[test["user_id"] == target]
    for book, actual in zip(t_test["book_id"], t_test["rating"]):
        row = [target, targets["activity"][i], book, actual]
        for measure in MEASURES:
            pred, n_used = predict(data, t_sims, target, book, measure, measure, K)
            row.append(pred)
            row.append(n_used)
        rows.append(row)
preds = pd.DataFrame(rows, columns=["target", "activity", "book", "actual",
                                    "pred_raw_cosine", "k_raw_cosine",
                                    "pred_mean_centered_cosine", "k_mean_centered_cosine",
                                    "pred_pearson", "k_pearson"])
preds.to_csv(out / "cs1_predictions.csv", index=False)

rows = []
for measure in MEASURES:
    result = evaluate(preds["actual"], preds["pred_" + measure])
    rows.append([measure, result["MAE"], result["RMSE"], result["coverage"], result["n_predicted"],
                 result["n_requested"]])
accuracy = pd.DataFrame(rows, columns=["measure", "MAE", "RMSE", "coverage_%",
                                       "n_predicted", "n_requested"])
accuracy.to_csv(out / "cs1_accuracy.csv", index=False)
print(accuracy.round(2).to_string(index=False))


# Numbers for the questions
# Q2.2: MAE of every target with each measure, and with just the target's own mean
rows = []
for i in range(len(targets)):
    target = targets["user_id"][i]
    user_preds = preds[preds["target"] == target]
    row = [target, targets["activity"][i]]
    for measure in MEASURES:
        row.append(evaluate(user_preds["actual"], user_preds["pred_" + measure])["MAE"])
    mean_only = [data["means"][target]] * len(user_preds)
    row.append(evaluate(user_preds["actual"], mean_only)["MAE"])
    rows.append(row)
per_user = pd.DataFrame(rows, columns=["target", "activity", "MAE_raw_cosine",
                                       "MAE_mean_centered_cosine", "MAE_pearson", "MAE_user_mean"])
per_user["mean_centered_worse_than_raw"] = per_user["MAE_mean_centered_cosine"] > per_user["MAE_raw_cosine"]
per_user.to_csv(out / "cs1_per_user.csv", index=False)

all_means = []
for target in preds["target"]:
    all_means.append(data["means"][target])
print("\nMAE when we only predict the user's mean:", round(evaluate(preds["actual"], all_means)["MAE"], 3))
print("users where mean-centering is worse than raw cosine:",
      per_user["mean_centered_worse_than_raw"].sum(), "of", len(per_user))

# Q2.3: same prediction with raw cosine and Pearson but different neighbors
rows = []
same = preds[preds["pred_raw_cosine"].round(6) == preds["pred_pearson"].round(6)]
for target, book, actual, pred in zip(same["target"], same["book"], same["actual"], same["pred_raw_cosine"]):
    t_sims = sims[sims["target"] == target]
    raters = t_sims[t_sims["neighbor"].isin(data["raters_of"][book])]
    raw_top = set(top_k(raters, "raw_cosine", K)["neighbor"])
    pearson_top = set(top_k(raters, "pearson", K)["neighbor"])
    rows.append([target, book, actual, pred, len(raw_top & pearson_top)])
same_pred = pd.DataFrame(rows, columns=["target", "book", "actual", "prediction", "shared_neighbors"])
same_pred.to_csv(out / "cs1_same_prediction.csv", index=False)
print(same_pred.to_string(index=False))
