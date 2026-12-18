"""
AIE425 Assignment 1 - Group 24
Author: Ahmed Marwan Salman Hussien (222100171)   Track: C
File: section2_neighborhood_cf/significance_weighting/s2p1_cs2_discount_factor.py - Section 2 Part 1, case study 2: the discount factor
Run from the project folder: python -m section2_neighborhood_cf.significance_weighting.s2p1_cs2_discount_factor
"""

import json
import pandas as pd
from utils import config
from utils.data_io import load_split, load_targets
from utils.metrics import evaluate
from section2_neighborhood_cf.user_based.user_cf import prepare, similarities, add_discount
from section2_neighborhood_cf.user_based.user_cf import score_column, top_k, predict, MEASURES

K = 10
out = config.RESULTS_DIR / "s2_user"
targets = load_targets()

# "none" = no discount, then every beta
settings = ["none"]
for beta in config.BETAS:
    settings.append(str(beta))


def run_predictions(data, sims, ratings):
    # predict the given ratings of the targets for every measure and beta
    rows = []
    for i in range(len(targets)):
        target = targets["user_id"][i]
        t_sims = sims[sims["target"] == target]
        mine = ratings[ratings["user_id"] == target]
        for book, actual in zip(mine["book_id"], mine["rating"]):
            for measure in MEASURES:
                for setting in settings:
                    column = score_column(measure, setting)
                    pred, n_used = predict(data, t_sims, target, book, measure, column, K)
                    rows.append([target, targets["activity"][i], book, actual, measure, setting, pred])
    return pd.DataFrame(rows, columns=["target", "activity", "book", "actual", "measure", "beta", "pred"])


def accuracy_table(preds):
    rows = []
    for measure in MEASURES:
        for setting in settings:
            method_preds = preds[(preds["measure"] == measure) & (preds["beta"] == setting)]
            result = evaluate(method_preds["actual"], method_preds["pred"])
            rows.append([measure, setting, result["MAE"], result["RMSE"], result["coverage"],
                         result["n_predicted"]])
    return pd.DataFrame(rows, columns=["measure", "beta", "MAE", "RMSE", "coverage_%", "n_predicted"])


data = prepare(load_split("train"))
sims = pd.read_pickle(config.PROCESSED_DIR / "cs1_similarities.pkl")


# Task 2: are beta = 5, 10, 20, 40 sensible for our overlap?
top10 = pd.read_csv(out / "cs1_top10.csv")
groups = [["all pairs with >= 1 common book", sims["n_common"]],
          ["top-10 neighbors without discount", top10["n_common"]]]
rows = []
for name, n in groups:
    row = [name, len(n), n.median(), n.quantile(0.75), n.quantile(0.90), n.max()]
    for beta in config.BETAS:
        row.append((n < beta).mean() * 100)
    rows.append(row)
columns = ["pairs", "count", "median", "p75", "p90", "max"]
for beta in config.BETAS:
    columns.append("% below " + str(beta))
overlap = pd.DataFrame(rows, columns=columns)
overlap.to_csv(out / "cs2_overlap_distribution.csv", index=False)
print(overlap.round(2).to_string(index=False))


# Tasks 1 and 3: DS = similarity x DF, and the new top-10 lists
for beta in config.BETAS:
    sims = add_discount(sims, beta)

rows = []
for target in targets["user_id"]:
    t_sims = sims[sims["target"] == target]
    for measure in MEASURES:
        for setting in settings:
            column = score_column(measure, setting)
            top = top_k(t_sims, column, K)
            for r in range(len(top)):
                rows.append([target, measure, setting, r + 1, top["neighbor"].iloc[r],
                             top["n_common"].iloc[r], top[measure].iloc[r], top[column].iloc[r]])
tops = pd.DataFrame(rows, columns=["target", "measure", "beta", "rank", "neighbor",
                                   "n_common", "similarity", "discounted"])
tops.to_csv(out / "cs2_top10.csv", index=False)


# Task 4: % of the top-10 neighbors replaced after discounting
rows = []
for measure in MEASURES:
    for setting in settings[1:]:
        replaced = []
        for target in targets["user_id"]:
            mine = tops[(tops["target"] == target) & (tops["measure"] == measure)]
            before = set(mine[mine["beta"] == "none"]["neighbor"])
            after = set(mine[mine["beta"] == setting]["neighbor"])
            replaced.append((K - len(before & after)) / K * 100)
        new_lists = tops[(tops["measure"] == measure) & (tops["beta"] == setting)]
        rows.append([measure, int(setting), sum(replaced) / len(replaced), new_lists["n_common"].mean()])
replaced_table = pd.DataFrame(rows, columns=["measure", "beta", "% neighbors replaced",
                                             "avg common books of new top-10"])
replaced_table.to_csv(out / "cs2_replaced.csv", index=False)
print(replaced_table.round(2).to_string(index=False))


# Tasks 5 and 6: test predictions before and after discounting
preds = run_predictions(data, sims, load_split("test"))
preds.to_csv(out / "cs2_predictions.csv", index=False)
test_table = accuracy_table(preds)
test_table.to_csv(out / "cs2_test_accuracy.csv", index=False)
print(test_table.round(3).to_string(index=False))


# Task 7: choose beta on VALIDATION (train_fit -> val), not on test
data_fit = prepare(load_split("train_fit"))
path = config.PROCESSED_DIR / "cs2_similarities_train_fit.pkl"
if path.exists():
    sims_fit = pd.read_pickle(path)
else:
    parts = []
    for target in targets["user_id"]:
        target_sims = similarities(data_fit, target)
        target_sims.insert(0, "target", target)
        parts.append(target_sims)
    sims_fit = pd.concat(parts)
    sims_fit.to_pickle(path)
for beta in config.BETAS:
    sims_fit = add_discount(sims_fit, beta)

val_preds = run_predictions(data_fit, sims_fit, load_split("val"))
val_table = accuracy_table(val_preds)
val_table.to_csv(out / "cs2_validation.csv", index=False)
print(val_table.round(3).to_string(index=False))

# criterion: lowest validation MAE (if equal: higher coverage)
discounted = val_table[val_table["beta"] != "none"]
best = {}
for measure in MEASURES:
    ranked = discounted[discounted["measure"] == measure]
    ranked = ranked.sort_values(["MAE", "coverage_%"], ascending=[True, False])
    best[measure] = int(ranked["beta"].iloc[0])
ranked = discounted.sort_values(["MAE", "coverage_%"], ascending=[True, False])
best["best_overall"] = {"measure": ranked["measure"].iloc[0], "beta": int(ranked["beta"].iloc[0])}
with open(out / "best_beta.json", "w") as f:
    json.dump(best, f, indent=2)
print("best beta:", best)


# Task 8: 2 cases where discounting helps and 2 where it hurts
measure = best["best_overall"]["measure"]
best_beta = str(best["best_overall"]["beta"])
before = preds[(preds["measure"] == measure) & (preds["beta"] == "none")].reset_index(drop=True)
after = preds[(preds["measure"] == measure) & (preds["beta"] == best_beta)].reset_index(drop=True)

compare = before[["target", "activity", "book", "actual"]].copy()
compare["pred_before"] = before["pred"]
compare["pred_after"] = after["pred"]
compare["error_before"] = (compare["actual"] - compare["pred_before"]).abs()
compare["error_after"] = (compare["actual"] - compare["pred_after"]).abs()
compare["change"] = compare["error_after"] - compare["error_before"]      # negative = discounting helped

helps = compare.sort_values("change").head(2).copy()
helps["effect"] = "helps"
hurts = compare.sort_values("change", ascending=False).head(2).copy()
hurts["effect"] = "hurts"
examples = pd.concat([helps, hurts])


def avg_common(target, book, column):
    # average common books of the neighbors used for this prediction
    t_sims = sims[sims["target"] == target]
    top = top_k(t_sims[t_sims["neighbor"].isin(data["raters_of"][book])], column, K)
    return top["n_common"].mean()


common_before = []
common_after = []
for target, book in zip(examples["target"], examples["book"]):
    common_before.append(avg_common(target, book, score_column(measure, "none")))
    common_after.append(avg_common(target, book, score_column(measure, best_beta)))
examples["common_books_before"] = common_before
examples["common_books_after"] = common_after
examples.to_csv(out / "cs2_examples.csv", index=False)
print(examples.round(2).to_string(index=False))


# Task 9: negative and undefined similarities
# only positive scores are used as neighbors; DF is between 0 and 1,
# so a negative score moves toward 0 but stays negative
rows = []
for measure in MEASURES:
    scores = sims[measure]
    negatives = sims[scores < 0]
    row = [measure, (scores > 0).sum(), (scores == 0).sum(), (scores < 0).sum(), scores.isna().sum(),
           negatives[measure].mean()]
    for beta in config.BETAS:
        row.append(negatives[score_column(measure, beta)].mean())
    rows.append(row)
columns = ["measure", "positive", "zero", "negative", "undefined_NaN", "avg negative"]
for beta in config.BETAS:
    columns.append("avg negative b" + str(beta))
negatives_table = pd.DataFrame(rows, columns=columns)
negatives_table.to_csv(out / "cs2_negatives.csv", index=False)
print(negatives_table.round(3).to_string(index=False))
