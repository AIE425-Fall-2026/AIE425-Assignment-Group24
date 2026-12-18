"""
AIE425 Assignment 1 - Group 24
Author: Wael Ahmed Mohamed Maamon Elzuhairy (222101888)   Track: A
File: section1_statistical_analysis/s1p1_rating_distribution.py - rating distribution and user behaviour
Run from the project folder: python -m section1_statistical_analysis.s1p1_rating_distribution
"""

import math
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# ---- A. paths (built from this file's location, never C:/Users/...) ----
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset" / "raw" / "ratings.csv"
OUT = ROOT / "results" / "s1_distribution"
OUT.mkdir(parents=True, exist_ok=True)

# ---- B. load the ratings: one row = one (user, book, rating) ----
ratings = pd.read_csv(DATA)

# ---- C. task 1: number of ratings and average rating per user and per book ----
per_user = ratings.groupby("user_id")["rating"].agg(["count", "mean"])
per_book = ratings.groupby("book_id")["rating"].agg(["count", "mean"])
per_user.to_csv(OUT / "ratings_per_user.csv")
per_book.to_csv(OUT / "ratings_per_book.csv")

# ---- D. task 1: global rating distribution (how many 1s, 2s, ... 5s) ----
dist = ratings["rating"].value_counts().sort_index()
dist.to_csv(OUT / "rating_distribution.csv")
print(dist)

# ---- E. task 2: density and sparsity (they add up to 100) ----
m = len(per_user)  # number of users
n = len(per_book)  # number of books
N_r = len(ratings)  # number of observed ratings
density = N_r / (m * n) * 100
sparsity = 100 - density
summary = pd.DataFrame({"users": [m], "books": [n], "ratings": [N_r],
                        "density": [density], "sparsity": [sparsity]})
summary.to_csv(OUT / "dataset_summary.csv", index=False)
print(summary.round(2).T)

# ---- F. task 3: percentages, then the bar chart of the distribution ----
percent = dist / N_r * 100
percent.to_csv(OUT / "rating_distribution_percent.csv")
print(percent.round(2))

plt.figure(figsize=(7, 4.5))
plt.bar(dist.index, dist.values)
plt.title("Rating frequency distribution (Goodbooks-10k)")
plt.xlabel("Rating")
plt.ylabel("Number of ratings")
plt.xticks([1, 2, 3, 4, 5])
for x, c in zip(dist.index, dist.values):
    plt.text(x, c, f"{c / N_r * 100:.1f}%", ha="center", va="bottom")
plt.tight_layout()
plt.savefig(OUT / "rating_distribution.png", dpi=150)
plt.close()

# ---- G. task 4: top 10% most-rated books and their share of all ratings ----
books_sorted = per_book["count"].sort_values(ascending=False)
n_top = int(n * 0.10)
top_books = books_sorted.head(n_top)
top_share = top_books.sum() / N_r * 100
top_books.to_csv(OUT / "top10pct_books.csv")

top_summary = pd.DataFrame({"n_top_books": [n_top],
                            "ratings_in_top": [top_books.sum()],
                            "share_percent": [top_share]})
top_summary.to_csv(OUT / "top10pct_share.csv", index=False)
print(top_summary.round(2).T)

# ---- H. tasks 5-6: strict / moderate / generous users ----
# rule: strict if average < mu - 0.5*sigma, generous if average > mu + 0.5*sigma
mu = per_user["mean"].mean()
sigma = per_user["mean"].std(ddof=0)  # ddof=0 -> divide by N
low_cut = mu - 0.5 * sigma
high_cut = mu + 0.5 * sigma
print("mu", round(mu, 3), "sigma", round(sigma, 3))
print("strict below", round(low_cut, 3), "- generous above", round(high_cut, 3))


def label_user(avg):
    # give one user's average rating a label
    if avg < low_cut:
        return "strict"
    elif avg > high_cut:
        return "generous"
    else:
        return "moderate"


per_user["category"] = per_user["mean"].apply(label_user)
per_user.to_csv(OUT / "ratings_per_user.csv")  # saved again, now with the category

# how many users per category, and how active they are
cat = per_user.groupby("category")["count"].agg(["size", "mean", "median"])
cat.columns = ["users", "avg_ratings_per_user", "median_ratings_per_user"]
cat["share_percent"] = cat["users"] / m * 100
cat = cat.loc[["strict", "moderate", "generous"]]
cat.to_csv(OUT / "user_categories.csv")
print(cat.round(2))

# ---- I. task 7: do users with more ratings give higher or lower averages? ----
# Pearson = straight-line link, Spearman = link between the rankings
pearson_r = per_user["count"].corr(per_user["mean"])
spearman_r = per_user["count"].corr(per_user["mean"], method="spearman")
print("Pearson r", round(pearson_r, 3), "- Spearman r", round(spearman_r, 3))

# 4 equally sized groups by activity (quartiles of the number of ratings)
per_user["activity_group"] = pd.qcut(per_user["count"], 4,
                                     labels=["Q1 fewest", "Q2", "Q3", "Q4 most"])
by_group = per_user.groupby("activity_group", observed=True).agg(
    users=("count", "size"), min_ratings=("count", "min"),
    max_ratings=("count", "max"), avg_of_averages=("mean", "mean"))
by_group.to_csv(OUT / "activity_vs_average.csv")
print(by_group.round(3))

# scatter plot: one dot per user
plt.figure(figsize=(7, 4.5))
plt.scatter(per_user["count"], per_user["mean"], s=3, alpha=0.15)
plt.title("Number of ratings vs average rating per user")
plt.xlabel("Number of ratings per user")
plt.ylabel("Average rating")
plt.tight_layout()
plt.savefig(OUT / "activity_vs_average.png", dpi=150)
plt.close()

# ---- J. task 8: three users with the same average but different histories ----
# the standard deviation of a user's ratings = how spread out they are
per_user["std"] = ratings.groupby("user_id")["rating"].std(ddof=0)
# only users with at least 50 ratings, so the averages mean something
pool = per_user[per_user["count"] >= 50].copy()
pool["mean_r"] = pool["mean"].round(2)

# for each average (2 decimals): how many users, and how different are their spreads?
by_mean = pool.groupby("mean_r")["std"].agg(["size", "min", "max"])
by_mean["spread"] = by_mean["max"] - by_mean["min"]
by_mean = by_mean[(by_mean["size"] >= 3) & (by_mean.index >= 3.5) & (by_mean.index <= 4.3)]
best_mean = by_mean["spread"].idxmax()
print("chosen average:", best_mean)

# the most consistent, a middle, and the most polarized user with that average
same_avg = pool[pool["mean_r"] == best_mean].sort_values("std")
picked = same_avg.iloc[[0, len(same_avg) // 2, -1]]
picked.to_csv(OUT / "three_users_same_average.csv")
print(picked.round(3))

# how many 1s, 2s, ... 5s each of the three gave
histories = ratings[ratings["user_id"].isin(picked.index)]
history_table = pd.crosstab(histories["user_id"], histories["rating"])
history_table = history_table.reindex(columns=[1, 2, 3, 4, 5], fill_value=0)
history_table.to_csv(OUT / "three_users_histories.csv")
print(history_table)

# one bar chart per user, same y-axis so they can be compared
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
for ax, user in zip(axes, picked.index):
    ax.bar(history_table.columns, history_table.loc[user].values)
    ax.set_title(f"User {user}: avg {picked.loc[user, 'mean']:.2f}, std {picked.loc[user, 'std']:.2f}")
    ax.set_xlabel("Rating")
axes[0].set_ylabel("Number of ratings")
fig.suptitle("Three users with the same average rating but different histories")
plt.tight_layout()
plt.savefig(OUT / "three_users_same_average.png", dpi=150)
plt.close()

# ---- K. Q1.2: same average, opposite preferences (small numerical example) ----
x = [5, 4, 3, 2, 1]  # user X on 5 books
y = [1, 2, 3, 4, 5]  # user Y on the same 5 books
mean_x = sum(x) / len(x)
mean_y = sum(y) / len(y)

# raw cosine on the ratings
dot = sum(a * b for a, b in zip(x, y))
norm_x = math.sqrt(sum(a * a for a in x))
norm_y = math.sqrt(sum(b * b for b in y))
raw_cosine = dot / (norm_x * norm_y)

# mean-centered cosine: subtract each user's average first
xc = [a - mean_x for a in x]
yc = [b - mean_y for b in y]
dot_c = sum(a * b for a, b in zip(xc, yc))
norm_xc = math.sqrt(sum(a * a for a in xc))
norm_yc = math.sqrt(sum(b * b for b in yc))
centered_cosine = dot_c / (norm_xc * norm_yc)

example = pd.DataFrame({"measure": ["average X", "average Y", "raw cosine", "mean-centered cosine"],
                        "value": [mean_x, mean_y, raw_cosine, centered_cosine]})
example.to_csv(OUT / "q1_2_example.csv", index=False)
print(example.round(3))
