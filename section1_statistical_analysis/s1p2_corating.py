"""
AIE425 Assignment 1 - Group 24
Author: Mohamed Yasser Mohamed Hamdy Fares (222101451)   Track: B
File: section1_statistical_analysis/s1p2_corating.py - S1 Part 2: co-rating evidence and similarity reliability
Run from the project folder: python -m section1_statistical_analysis.s1p2_corating

Definitions used throughout (training data only):
    I_uv      = books rated by both target u and candidate v;  n_corated = |I_uv|
    eligible  = n_corated >= config.MIN_CORATED (1); with 0 shared books the similarity is undefined
    raw cosine (L05) over I_uv;  Jaccard (L05) = n_corated / (|I_u| + |I_v| - n_corated)
    low overlap = n_corated <= 3;  high overlap = n_corated >= 25;  high cosine = raw cosine >= 0.99
"""

from utils import config
from utils.data_io import load_split, load_targets
import matplotlib.pyplot as plt
import pandas as pd

df = load_split("train")

target_u = load_targets()

target_u_id = target_u["user_id"]

# ---------- Task 1: co-rated counts ----------

df_target = df[df["user_id"].isin(target_u_id)][["user_id","book_id"]]
df_all = df[["user_id","book_id"]]

merged = pd.merge(
    df_target,df_all,on="book_id",suffixes=("_target","_neighbor")
)


merged_filterd = merged[merged["user_id_target"] != merged["user_id_neighbor"]]

results = (merged_filterd.groupby(["user_id_target","user_id_neighbor"]).size().reset_index(name = "n_corated"))
results.columns = ["target", "neighbor", "n_corated"]
results = results[results["n_corated"] >= config.MIN_CORATED]   # 0 shared books -> undefined, never 0

out = config.RESULTS_DIR / "s1_corating" 
out.mkdir(parents=True, exist_ok=True)       
results.to_csv(out / "corated_counts.csv", index=False)   


summary = results.groupby("target")["n_corated"].agg(["count","min","median","max"])
summary = summary.reset_index()
summary.columns = ["target", "eligible neighbors", "min", "median", "max"]

summary.to_csv(out / "corated_summary.csv",index=False)

# ---------- Task 2: low overlap, high raw cosine ----------
df_target = df[df["user_id"].isin(target_u_id)][["user_id","book_id","rating"]]
df_all = df[["user_id","book_id","rating"]]

merged = pd.merge(
    df_target,df_all,on="book_id",suffixes=("_target","_neighbor")
)
merged_filterd = merged[merged["user_id_target"] != merged["user_id_neighbor"]].copy()
merged_filterd["Rt x Ru"] = merged_filterd["rating_target"] * merged_filterd["rating_neighbor"]
merged_filterd["Rt**2"] = merged_filterd["rating_target"] ** 2
merged_filterd["Ru**2"] = merged_filterd["rating_neighbor"] ** 2


def raw_cos(df):
    ab = df["Rt x Ru"]
    aa = df["Rt**2"]**0.5
    bb = df["Ru**2"]**0.5
    return ab/(aa*bb)

user_item_matrix = merged_filterd.groupby(["user_id_target","user_id_neighbor"])[["Rt x Ru","Rt**2","Ru**2"]].sum()
user_item_matrix = user_item_matrix.reset_index()
user_item_matrix.columns = ["target","neighbor","Rt x Ru","Rt**2","Ru**2"]
user_item_matrix["raw_cosine"] = raw_cos(user_item_matrix)

pairs_cosine = pd.merge(
    results[["target","neighbor","n_corated"]],
    user_item_matrix[["target","neighbor","raw_cosine"]],
    on = ["target","neighbor"]
)
pairs_with_low_n_corated = len(pairs_cosine[(pairs_cosine["n_corated"] <= 3)])
large_cos = len(pairs_cosine[(pairs_cosine["n_corated"] <= 3)  & (pairs_cosine["raw_cosine"] >= 0.99)])

chosen_low = pairs_cosine[(pairs_cosine["n_corated"] <= 3)  & (pairs_cosine["raw_cosine"] >= 0.99)].sample(5,random_state=config.SEED)
low = pairs_cosine[(pairs_cosine["n_corated"] <= 3)]["raw_cosine"]

evidence_low = chosen_low[["target", "neighbor"]].merge(
    merged_filterd,
    left_on=["target", "neighbor"],
    right_on=["user_id_target", "user_id_neighbor"],
)[["target", "neighbor", "book_id", "rating_target", "rating_neighbor"]]

chosen_low.to_csv(out/"low_overlap_high_cosine.csv",index=False)
evidence_low.to_csv(out/"low_overlap_evidence.csv",index=False)
pairs_cosine.to_csv(out/"pairs_cosine.csv",index=False)

pairs_with_high_n_corated = len(pairs_cosine[(pairs_cosine["n_corated"] >= 25)])
large_cos_1 = len(pairs_cosine[(pairs_cosine["n_corated"] >= 25)  & (pairs_cosine["raw_cosine"] >= 0.99)])
high = pairs_cosine[(pairs_cosine["n_corated"] >= 25)]["raw_cosine"]
chosen_high = pairs_cosine[(pairs_cosine["n_corated"] >= 25)].sample(n=5,random_state=config.SEED)


comparison = pd.DataFrame([
    {"group": "low overlap (≤ 3)", "pairs": pairs_with_low_n_corated, "mean_cosine": low.mean(),
     "min": low.min(), "max": low.max(), "% >= 0.99": large_cos / pairs_with_low_n_corated * 100},
    {"group": "high overlap (≥ 25)","pairs": pairs_with_high_n_corated, "mean_cosine": high.mean(),
     "min": high.min(), "max": high.max(), "% >= 0.99": large_cos_1 / pairs_with_high_n_corated * 100},
])

chosen_high.to_csv(out/"high_overlap_pairs.csv", index=False)

# share of high-cosine pairs for each small overlap size (1, 2, 3 shared books)
by_n = pairs_cosine[pairs_cosine["n_corated"] <= 3].groupby("n_corated")["raw_cosine"]
pd.DataFrame({"pairs": by_n.size(), "pct_cosine_ge_0.99": by_n.apply(lambda c: (c >= 0.99).mean() * 100)}).reset_index().to_csv(
    out / "low_overlap_by_n.csv", index=False)
comparison.to_csv(out/"overlap_comparison.csv", index=False)

target_items_count = df_target.groupby("user_id").size().reset_index(name = "n_items")
user_items_count = df_all.groupby("user_id").size().reset_index(name = "n_items")

x = pairs_cosine.merge(
    target_items_count,
    left_on="target",
    right_on="user_id"
)
updated_user_item_matrix = x.merge(
    user_items_count,
     left_on="neighbor",
    right_on="user_id"
)

def jaccard(df):
    return df["n_corated"] / (df["n_items_x"] + df["n_items_y"] - df["n_corated"])

updated_user_item_matrix["jaccard"] = jaccard(updated_user_item_matrix)
updated_user_item_matrix = updated_user_item_matrix.drop(columns=["user_id_x", "user_id_y"])
updated_user_item_matrix = updated_user_item_matrix.rename(columns={"n_items_x": "n_target", "n_items_y": "n_neighbor"})


selected = pd.concat([
    chosen_low[["target", "neighbor"]].assign(group="low overlap (≤ 3)"),
    chosen_high[["target", "neighbor"]].assign(group="high overlap (≥ 25)"),
])

selected_pairs_jaccard = selected.merge(updated_user_item_matrix, on=["target", "neighbor"])
selected_pairs_jaccard = selected_pairs_jaccard[
    ["group", "target", "neighbor", "n_corated", "n_target", "n_neighbor", "raw_cosine", "jaccard"]
]

selected_pairs_jaccard.to_csv(out / "selected_pairs_jaccard.csv", index=False)
updated_user_item_matrix.to_csv(out/"pairs_similarity.csv",index=False)


# ---------- Task 5: scatter plot of raw cosine vs number of co-rated books ----------
g_low  = pairs_cosine[pairs_cosine["n_corated"] <= 3]
g_mid  = pairs_cosine[(pairs_cosine["n_corated"] > 3) & (pairs_cosine["n_corated"] < 25)]
g_high = pairs_cosine[pairs_cosine["n_corated"] >= 25]          

s_low = g_low.sample(20000, random_state=config.SEED)
s_mid = g_mid.sample(30000, random_state=config.SEED)

fig, ax = plt.subplots(figsize=(10, 6))                     
ax.scatter(s_mid["n_corated"],  s_mid["raw_cosine"],  s=2, alpha=0.15, color="grey", label="medium overlap (4–24)")
ax.scatter(s_low["n_corated"],  s_low["raw_cosine"],  s=2, alpha=0.3,  color="red",  label="low overlap (≤ 3)")
ax.scatter(g_high["n_corated"], g_high["raw_cosine"], s=2, alpha=0.3,  color="blue", label="high overlap (≥ 25)")

ax.set_title("Raw cosine vs number of co-rated books (30 targets, train; low and medium groups sampled, seed 425)")
ax.set_xlabel("Number of co-rated books |I_uv|")
ax.set_ylabel("Raw cosine similarity")
ax.legend(markerscale=5)
fig.savefig(out / "cosine_vs_corated.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------- Task 6: do high cosine and high Jaccard occur together? ----------
pearson_corr = updated_user_item_matrix["raw_cosine"].corr(updated_user_item_matrix["jaccard"])
spear_corr = updated_user_item_matrix["raw_cosine"].corr(updated_user_item_matrix["jaccard"],method="spearman")

high_cos = updated_user_item_matrix["raw_cosine"] >= 0.99  
jac_threshold = updated_user_item_matrix["jaccard"].quantile(0.9)
high_jac = updated_user_item_matrix["jaccard"] >= jac_threshold

cosine_jaccard_agreement = pd.crosstab(high_cos,high_jac,rownames=["cosine >= 0.99"], colnames=["Jaccard top 10%"])
cosine_jaccard_agreement.to_csv(out/"cosine_jaccard_agreement.csv")      # keep the row labels
pd.DataFrame([{"pearson": pearson_corr, "spearman": spear_corr, "jaccard_top10_threshold": jac_threshold,
               "high_cos_pairs": int(high_cos.sum()), "high_cos_and_high_jac": int((high_cos & high_jac).sum())}]
             ).to_csv(out / "cosine_jaccard_correlation.csv", index=False)

sample = updated_user_item_matrix.sample(n = 50000,random_state=config.SEED)
fig, ax = plt.subplots(figsize=(10, 6))                     
ax.scatter(sample["jaccard"],sample["raw_cosine"],  s=2, alpha=0.15, color="blue")
ax.axhline(0.99, color="red", linestyle="--", linewidth=1, label="cosine = 0.99")
ax.axvline(jac_threshold, color="black", linestyle="--", linewidth=1, label=f"Jaccard top 10% (>= {jac_threshold:.3f})")
ax.set_title("Raw cosine vs Jaccard similarity (50,000 sampled pairs, seed 425)")
ax.set_xlabel("Jaccard similarity")
ax.set_ylabel("Raw cosine similarity")
ax.legend(markerscale=5)
fig.savefig(out / "cosine_jaccard_agreement.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------- Task 7: high agreement on shared books, low overlap relative to full histories ----------
# agreement = mean absolute rating difference (MAD) over shared books; MAD = 0 -> identical ratings
merged_filterd["abs_diff"] = abs(merged_filterd["rating_target"] - merged_filterd["rating_neighbor"])
MAD = merged_filterd.groupby(["user_id_target","user_id_neighbor"])["abs_diff"].mean().reset_index()
MAD.columns = ["target", "neighbor", "mad"]

x = updated_user_item_matrix.merge(MAD, on=["target", "neighbor"])

agree_all = x[(x["n_corated"] >= 3) & (x["mad"] == 0)]
agree_low = agree_all[agree_all["jaccard"] <= 0.03]
# 5 examples from different targets, most shared books first (the strongest cases)
agreement_low_overlap = agree_low.sort_values(["n_corated", "target"], ascending=[False, True]).drop_duplicates("target").head(5)
agreement_low_overlap.to_csv(out/"agreement_low_overlap.csv",index=False)
pd.DataFrame([{"pairs_n3_mad0": len(agree_all), "of_which_jaccard_le_0.03": len(agree_low),
               "share_%": len(agree_low) / len(agree_all) * 100}]).to_csv(out / "agreement_summary.csv", index=False)
agreement_low_overlap[["target", "neighbor"]].merge(
    merged_filterd, left_on=["target", "neighbor"], right_on=["user_id_target", "user_id_neighbor"]
)[["target", "neighbor", "book_id", "rating_target", "rating_neighbor"]].to_csv(out / "agreement_evidence.csv", index=False)


# ---------- Q1.6: more co-rated books does not necessarily mean higher cosine ----------
def cosine_of(a, b):
    # raw cosine of two rating lists over the same books
    top = sum(x * y for x, y in zip(a, b))
    return top / (sum(x * x for x in a) ** 0.5 * sum(y * y for y in b) ** 0.5)

u2, v2 = [5, 4], [5, 4]            # 2 shared books, identical ratings
u3, v3 = [5, 4, 5], [5, 4, 1]      # one more shared book, rated 5 vs 1
pd.DataFrame([
    {"case": "2 co-rated books", "ratings_u": str(u2), "ratings_v": str(v2), "n_corated": 2, "raw_cosine": cosine_of(u2, v2)},
    {"case": "3 co-rated books", "ratings_u": str(u3), "ratings_v": str(v3), "n_corated": 3, "raw_cosine": cosine_of(u3, v3)},
]).to_csv(out / "q16_counterexample.csv", index=False)
print("S1 Part 2 files saved to", out)
