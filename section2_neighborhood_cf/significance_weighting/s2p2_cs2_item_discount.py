"""
AIE425 Assignment 1 - Group 24
Author: Mohamed Yasser Mohamed Hamdy Fares (222101451)   Track: D
File: section2_neighborhood_cf/significance_weighting/s2p2_cs2_item_discount.py - S2 Part 2, Case study 2: item-based significance weighting
Run from the project folder: python -m section2_neighborhood_cf.significance_weighting.s2p2_cs2_item_discount

Tasks (spec p.8):
    1. number of common raters for each item pair
    2. discount factor with the same thresholds as Part 1 (config.BETAS)
    3. top-10 similar items before and after discounting
    4. effect of discounting on accuracy and coverage
    5. best user-based vs best item-based on identical eligible test pairs, each method's coverage reported separately
    6. is item-based discounting more effective for popular books than for rarely rated ones?

Protocol:
    - target books: Case study 1's list if results/s2_item/item_target_books.csv exists, otherwise 10 frequently rated
      (top 5% by training count) + 10 rarely rated books (bottom 10%, at least 10 test ratings), seed 425
    - eligible pairs: test (or validation) ratings of the target books; at most PAIRS_PER_BOOK per book (seed 425)
    - beta and k chosen on validation (model built on train_fit), then the model is rebuilt on the full 80% (train)
    - a pair without any positively similar item rated by the user gets no prediction (NaN), never a default rating
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import config
from utils.data_io import load_split
from utils.metrics import evaluate
from section2_neighborhood_cf.item_based.item_cf_discount import build, item_similarities, discount, top_items, predict
from section2_neighborhood_cf.item_based.user_cf_fast import predict_pairs, user_top_neighbors
from utils.data_io import load_targets

OUT = config.RESULTS_DIR / "s2_item_discount"
OUT.mkdir(parents=True, exist_ok=True)
BETAS = ["none"] + list(config.BETAS)          # none, 5, 10, 20, 40
KS = config.K_NEIGHBORS                        # 5, 10, 20, 40
PAIRS_PER_BOOK = 100
N_EACH = config.N_TARGET_ITEMS // 2            # 10 frequent + 10 rare

train, train_fit = load_split("train"), load_split("train_fit")
val, test = load_split("val"), load_split("test")


# ---------- target books ----------
cs1_file = config.RESULTS_DIR / "s2_item" / "item_target_books.csv"   # Wael's Case study 1 books
if cs1_file.exists():
    targets = pd.read_csv(cs1_file).rename(columns={"book": "book_id"})   # same books as Case study 1
    targets["group"] = targets["group"].replace({"frequent": "popular"})
    source = "Case study 1 (results/s2_item/item_target_books.csv)"
else:
    n_tr = train.groupby("book_id").size()
    n_te = test.groupby("book_id").size().reindex(n_tr.index, fill_value=0)
    pop = n_tr[n_tr >= n_tr.quantile(0.95)].index
    rare = n_tr[(n_tr <= n_tr.quantile(0.10)) & (n_te >= 10)].index
    rng = np.random.default_rng(config.SEED)
    targets = pd.DataFrame({"book_id": np.r_[rng.choice(pop, N_EACH, replace=False), rng.choice(rare, N_EACH, replace=False)],
                            "group": ["popular"] * N_EACH + ["rare"] * N_EACH})
    targets["n_train"] = targets["book_id"].map(n_tr)
    targets["n_test"] = targets["book_id"].map(n_te)
    source = "selected here: top 5% / bottom 10% of books by training ratings, seed 425"
if "group" not in targets.columns:            # Case study 1 file without a group column: split at the median count
    n_tr = train.groupby("book_id").size()
    targets["n_train"] = targets["book_id"].map(n_tr)
    targets["group"] = np.where(targets["n_train"] >= targets["n_train"].median(), "popular", "rare")
targets.to_csv(OUT / "target_books.csv", index=False)
group_of = dict(zip(targets["book_id"], targets["group"]))
print("target books:", source)


def eligible_pairs(ratings, model):
    # held-out ratings of the target books by users known to the model, at most PAIRS_PER_BOOK per book
    d = ratings[ratings["book_id"].isin(targets["book_id"]) & ratings["user_id"].isin(model["user_pos"])]
    d = d.sample(frac=1, random_state=config.SEED).groupby("book_id").head(PAIRS_PER_BOOK)   # shuffle, keep the first n per book
    d = d.sort_values(["book_id", "user_id"])
    return d.rename(columns={"user_id": "user", "book_id": "book", "rating": "actual"})[["user", "book", "actual"]]


def all_predictions(model, pairs, sims_of):
    # item-based predictions for every (beta, k)
    rows = []
    for b, g in pairs.groupby("book"):
        sims = sims_of[b]
        for beta in BETAS:
            scores = discount(sims, beta)
            for k in KS:
                for u, actual in zip(g["user"], g["actual"]):
                    p, n = predict(model, sims, scores, u, k)
                    rows.append([str(beta), k, u, b, actual, p, n])
    return pd.DataFrame(rows, columns=["beta", "k", "user", "book", "actual", "pred", "n_used"])


def scores_table(df, keys):
    rows = []
    for key, g in df.groupby(keys, sort=False):
        e = evaluate(g["actual"].values, g["pred"].values)
        rows.append({**dict(zip(keys, key if isinstance(key, tuple) else (key,))), **e})
    return pd.DataFrame(rows)


# ---------- choose beta and k on validation ----------
m_fit = build(train_fit)
sims_fit = {b: item_similarities(m_fit, b) for b in targets["book_id"]}
val_pairs = eligible_pairs(val, m_fit)
val_pred = all_predictions(m_fit, val_pairs, sims_fit)
val_grid = scores_table(val_pred, ["beta", "k"])
val_grid.to_csv(OUT / "validation_grid.csv", index=False)
# criterion: lowest validation MAE; coverage is the same for every beta and k (discounting never changes the sign of
# a similarity and k only caps the neighbors), so ranking by MAE does not hide a coverage difference
best = val_grid.sort_values(["MAE", "coverage"], ascending=[True, False]).iloc[0]
BEST_BETA = best["beta"] if best["beta"] == "none" else int(best["beta"])
BEST_K = int(best["k"])
json.dump({"measure": "adjusted_cosine", "beta": BEST_BETA, "k": BEST_K,
           "criterion": "lowest validation MAE (coverage identical for all settings)"},
          open(OUT / "best_item_config.json", "w"), indent=2)
print(f"best item-based setting on validation: beta={BEST_BETA}, k={BEST_K}")


# ---------- final model on the full training set ----------
model = build(train)
sims = {b: item_similarities(model, b) for b in targets["book_id"]}

# Task 1: common raters for each item pair
pairs_rows = []
for b, s in sims.items():
    pairs_rows.append(s.assign(target=b)[["target", "book", "n_common", "adj_cosine"]])
item_pairs = pd.concat(pairs_rows)
item_pairs.to_csv(OUT / "item_pairs_common_raters.csv", index=False)
common = item_pairs.groupby("target")["n_common"].agg(["count", "min", "median", "max"]).reset_index()
common.columns = ["target", "candidate_items", "min_common", "median_common", "max_common"]
common["group"] = common["target"].map(group_of)
common["undefined_similarity"] = item_pairs.groupby("target")["adj_cosine"].apply(lambda s: s.isna().sum()).values
common.to_csv(OUT / "common_raters_summary.csv", index=False)

# Tasks 2-3: discounted similarity and top-10 lists before / after discounting
top_rows, stab_rows = [], []
for b, s in sims.items():
    before = top_items(s, discount(s, "none"), config.TOP_N)
    for beta in BETAS:
        after = top_items(s, discount(s, beta), config.TOP_N)
        for rank, r in enumerate(after.itertuples(), start=1):
            top_rows.append([b, group_of[b], str(beta), rank, r.book, r.n_common, r.adj_cosine, r.score])
        if beta != "none":
            replaced = len(set(before["book"]) - set(after["book"])) / max(len(before), 1) * 100
            stab_rows.append([b, group_of[b], beta, replaced, before["n_common"].median(), after["n_common"].median(),
                              before["adj_cosine"].mean(), after["adj_cosine"].mean()])
pd.DataFrame(top_rows, columns=["target", "group", "beta", "rank", "book", "n_common", "adj_cosine", "score"]).to_csv(
    OUT / "top10_before_after.csv", index=False)
stability = pd.DataFrame(stab_rows, columns=["target", "group", "beta", "pct_top10_replaced", "median_common_before",
                                             "median_common_after", "mean_adjcos_before", "mean_adjcos_after"])
stability.to_csv(OUT / "top10_stability.csv", index=False)

# Task 4: accuracy and coverage with and without discounting (test, best k)
test_pairs = eligible_pairs(test, model)
test_pred = all_predictions(model, test_pairs, sims)
test_pred["group"] = test_pred["book"].map(group_of)
test_pred.to_csv(OUT / "item_predictions_test.csv", index=False)
acc = scores_table(test_pred[test_pred["k"] == BEST_K], ["beta"])
acc.to_csv(OUT / "accuracy_by_beta.csv", index=False)
scores_table(test_pred, ["beta", "k"]).to_csv(OUT / "accuracy_by_beta_k.csv", index=False)

# Task 5: best user-based vs best item-based on identical test pairs
ub = json.loads((config.RESULTS_DIR / "s2_user" / "best_config.json").read_text())
item_best = test_pred[(test_pred["beta"] == str(BEST_BETA)) & (test_pred["k"] == BEST_K)].reset_index(drop=True)
user_pred, user_used = predict_pairs(model, item_best[["user", "book"]], ub["beta"], ub["k"])
cmp = item_best[["user", "book", "group", "actual"]].copy()
cmp["pred_item"], cmp["pred_user"] = item_best["pred"].values, user_pred
cmp["n_used_item"], cmp["n_used_user"] = item_best["n_used"].values, user_used
cmp.to_csv(OUT / "user_vs_item_predictions.csv", index=False)

both_ok = cmp.dropna(subset=["pred_item", "pred_user"])
rows = []
for name, col in [("user-based (" + ub["measure"] + f", beta={ub['beta']}, k={ub['k']})", "pred_user"),
                  (f"item-based (adjusted cosine, beta={BEST_BETA}, k={BEST_K})", "pred_item")]:
    full = evaluate(cmp["actual"].values, cmp[col].values)
    com = evaluate(both_ok["actual"].values, both_ok[col].values)
    rows.append({"method": name, "coverage_%": full["coverage"], "n_predicted": full["n_predicted"],
                 "n_requested": full["n_requested"], "MAE_own_predictions": full["MAE"], "RMSE_own_predictions": full["RMSE"],
                 "MAE_common_pairs": com["MAE"], "RMSE_common_pairs": com["RMSE"], "n_common_pairs": len(both_ok)})
pd.DataFrame(rows).to_csv(OUT / "user_vs_item_comparison.csv", index=False)
grp_rows = []
for grp, g in both_ok.groupby("group"):
    for col in ["pred_user", "pred_item"]:
        e = evaluate(g["actual"].values, g[col].values)
        grp_rows.append({"group": grp, "method": col.replace("pred_", ""), "MAE": e["MAE"], "RMSE": e["RMSE"], "pairs": len(g)})
pd.DataFrame(grp_rows).to_csv(OUT / "user_vs_item_by_group.csv", index=False)

# Task 6: is discounting more effective for popular books than for rare ones?
eff = scores_table(test_pred[test_pred["k"] == BEST_K], ["group", "beta"])
base = eff[eff["beta"] == "none"].set_index("group")["MAE"]
eff["MAE_change_vs_none"] = eff["MAE"] - eff["group"].map(base)
eff = eff.merge(stability.assign(beta=stability["beta"].astype(str)).groupby(["group", "beta"])["pct_top10_replaced"].mean().reset_index(),
                on=["group", "beta"], how="left")
eff = eff.merge(common.groupby("group")["median_common"].median().rename("median_common_raters").reset_index(), on="group")
eff.to_csv(OUT / "popular_vs_rare.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for grp, g in eff[eff["beta"] != "none"].groupby("group"):
    ax[0].plot(g["beta"].astype(int), g["pct_top10_replaced"], marker="o", label=grp)
    ax[1].plot(g["beta"].astype(int), g["MAE_change_vs_none"], marker="o", label=grp)
ax[0].set_title("Top-10 similar items replaced by discounting")
ax[0].set_xlabel("Discount threshold β")
ax[0].set_ylabel("Top-10 items replaced (%)")
ax[1].axhline(0, color="black", linestyle="--", linewidth=1)
ax[1].set_title(f"Change in test MAE vs no discount (k = {BEST_K})")
ax[1].set_xlabel("Discount threshold β")
ax[1].set_ylabel("MAE(β) − MAE(no discount)")
for a in ax:
    a.set_xticks(config.BETAS)
    a.legend(title="target books")
fig.suptitle("Item-based significance weighting: popular vs rarely rated target books")
fig.savefig(OUT / "popular_vs_rare_discount.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# ---------- evidence for Q2.11 and Q2.12 ----------
b = both_ok.copy()
b["err_item"] = (b["actual"] - b["pred_item"]).abs()
b["err_user"] = (b["actual"] - b["pred_user"]).abs()
b["user_mean"] = b["user"].map(lambda u: model["means"][model["user_pos"][u]])
b["dev_actual"] = (b["actual"] - b["user_mean"]).abs()
b["shift_item"] = (b["pred_item"] - b["user_mean"]).abs()
b["shift_user"] = (b["pred_user"] - b["user_mean"]).abs()
q = {
    "pairs": len(b),
    "std_pred_item": b["pred_item"].std(), "std_pred_user": b["pred_user"].std(), "std_actual": b["actual"].std(),
    "mean_shift_from_user_mean_item": b["shift_item"].mean(), "mean_shift_from_user_mean_user": b["shift_user"].mean(),
    "mean_abs_deviation_actual_from_user_mean": b["dev_actual"].mean(),
    "MAE_item_when_actual_far_from_mean": b.loc[b["dev_actual"] >= 1.5, "err_item"].mean(),
    "MAE_user_when_actual_far_from_mean": b.loc[b["dev_actual"] >= 1.5, "err_user"].mean(),
    "pairs_actual_far_from_mean": int((b["dev_actual"] >= 1.5).sum()),
    "MAE_item_when_actual_near_mean": b.loc[b["dev_actual"] < 0.5, "err_item"].mean(),
    "MAE_user_when_actual_near_mean": b.loc[b["dev_actual"] < 0.5, "err_user"].mean(),
    "pairs_item_error_ge_2": int((b["err_item"] >= 2).sum()),
}
# neighborhood stability: how many of the top-10 neighbors survive when training grows from train_fit (64%) to train (80%)
stab = []
for t in targets["book_id"]:
    a1 = set(top_items(sims_fit[t], discount(sims_fit[t], BEST_BETA), config.TOP_N)["book"])
    a2 = set(top_items(sims[t], discount(sims[t], BEST_BETA), config.TOP_N)["book"])
    stab.append(["item", t, group_of[t], len(a1 & a2) / config.TOP_N * 100])
for u in load_targets()["user_id"]:
    a1 = user_top_neighbors(m_fit, u, ub["beta"], config.TOP_N)
    a2 = user_top_neighbors(model, u, ub["beta"], config.TOP_N)
    stab.append(["user", u, "target user", len(a1 & a2) / config.TOP_N * 100])
stab = pd.DataFrame(stab, columns=["method", "id", "group", "pct_top10_kept_train_fit_to_train"])
stab.to_csv(OUT / "q211_neighbor_stability.csv", index=False)
q["item_top10_kept_%"] = stab[stab["method"] == "item"]["pct_top10_kept_train_fit_to_train"].mean()
q["item_top10_kept_popular_%"] = stab[stab["group"] == "popular"]["pct_top10_kept_train_fit_to_train"].mean()
q["item_top10_kept_rare_%"] = stab[stab["group"] == "rare"]["pct_top10_kept_train_fit_to_train"].mean()
q["user_top10_kept_%"] = stab[stab["method"] == "user"]["pct_top10_kept_train_fit_to_train"].mean()
pd.DataFrame([q]).to_csv(OUT / "q211_stability_evidence.csv", index=False)
b.sort_values("err_item", ascending=False).head(10).to_csv(OUT / "q211_largest_item_errors.csv", index=False)

print(acc[["beta", "MAE", "RMSE", "coverage"]].round(4).to_string(index=False))
print(pd.read_csv(OUT / "user_vs_item_comparison.csv").round(4).to_string(index=False))
print("files saved to", OUT)
