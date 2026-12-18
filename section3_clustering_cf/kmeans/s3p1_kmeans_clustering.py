"""
AIE425 Assignment 1 - Group 24
Author: Ahmed Marwan Salman Hussien (222100171)   Track: C
File: section3_clustering_cf/kmeans/s3p1_kmeans_clustering.py - Section 3 Part 1, tasks 1-6: clustering the users with K-means
Run from the project folder: python -m section3_clustering_cf.kmeans.s3p1_kmeans_clustering
"""

import json
import time
import pandas as pd
import matplotlib.pyplot as plt
from utils import config
from utils.data_io import load_split
from utils.kmeans import user_features, zscore, kmeans, silhouette

out = config.RESULTS_DIR / "s3_kmeans"
out.mkdir(parents=True, exist_ok=True)


# Task 1: the 3 features of every user, from training ratings only
train = load_split("train")
X, users = user_features(train)            # [mean rating, log(1 + n), std]
print("users:", len(users))


# Task 2: z-score each feature
Z, mu, sigma = zscore(X)

features = pd.DataFrame({"user_id": users,
                         "mean_rating": X[:, 0], "log_activity": X[:, 1], "rating_std": X[:, 2],
                         "z_mean_rating": Z[:, 0], "z_log_activity": Z[:, 1], "z_rating_std": Z[:, 2]})
features.to_csv(out / "user_features.csv", index=False)

zscore_params = pd.DataFrame({"feature": ["mean_rating", "log_activity", "rating_std"],
                              "mu": mu, "sigma": sigma})
zscore_params.to_csv(out / "zscore_params.csv", index=False)
print(zscore_params.round(3).to_string(index=False))


# Tasks 3 and 4: K-means for every K, then WCSS, silhouette and cluster sizes
summary = []
sizes = []
for K in config.K_CLUSTERS:
    start = time.time()
    labels, centroids, wcss = kmeans(Z, K, config.SEED, config.KMEANS_N_INIT, config.KMEANS_MAX_ITER)
    seconds = time.time() - start

    # silhouette on a fixed random sample of users (the full data is too big)
    sil = silhouette(Z, labels, config.SILHOUETTE_SAMPLE, config.SEED)

    # the same silhouette on 3 other samples, to see how much it changes
    other = []
    for seed in [1, 2, 3]:
        other.append(silhouette(Z, labels, config.SILHOUETTE_SAMPLE, seed))

    # cluster of every user -> used by Section 3 Parts 2 and 3
    clusters = pd.DataFrame({"user_id": users, "cluster": labels})
    clusters.to_csv(out / ("clusters_K" + str(K) + ".csv"), index=False)

    # centroids in z-score units and back in the original units
    cents = pd.DataFrame(centroids, columns=["z_mean_rating", "z_log_activity", "z_rating_std"])
    cents.insert(0, "cluster", range(K))
    cents["mean_rating"] = centroids[:, 0] * sigma[0] + mu[0]
    cents["log_activity"] = centroids[:, 1] * sigma[1] + mu[1]
    cents["rating_std"] = centroids[:, 2] * sigma[2] + mu[2]
    cents.to_csv(out / ("centroids_K" + str(K) + ".csv"), index=False)

    counts = clusters["cluster"].value_counts().sort_index()
    for c in range(K):
        sizes.append([K, c, counts.get(c, 0)])

    summary.append([K, wcss, sil, min(other), max(other), counts.min(), counts.max(), counts.mean(),
                    seconds])
    print("K =", K, "| WCSS =", round(wcss, 1), "| silhouette =", round(sil, 3),
          "| sizes", counts.min(), "-", counts.max(), "|", round(seconds, 1), "s")

summary = pd.DataFrame(summary, columns=["K", "WCSS", "silhouette", "silhouette_min_other",
                                         "silhouette_max_other", "smallest_cluster",
                                         "largest_cluster", "average_cluster", "kmeans_seconds"])
summary.to_csv(out / "kmeans_summary.csv", index=False)
pd.DataFrame(sizes, columns=["K", "cluster", "users"]).to_csv(out / "cluster_sizes.csv", index=False)


# Task 5: elbow curve and silhouette vs K
plt.figure(figsize=(6, 4))
plt.plot(summary["K"], summary["WCSS"], marker="o")
plt.title("Elbow curve: WCSS vs number of clusters K")
plt.xlabel("number of clusters K")
plt.ylabel("WCSS (within-cluster sum of squares)")
plt.grid(True)
plt.savefig(out / "elbow_curve.png", dpi=150, bbox_inches="tight")
plt.close()

plt.figure(figsize=(6, 4))
plt.plot(summary["K"], summary["silhouette"], marker="o", color="darkorange")
plt.title("Silhouette score vs number of clusters K")
plt.xlabel("number of clusters K")
plt.ylabel("average silhouette score (5,000 users)")
plt.grid(True)
plt.savefig(out / "silhouette_vs_k.png", dpi=150, bbox_inches="tight")
plt.close()


# Task 6: choosing K
# elbow: how much WCSS falls for each extra cluster (the K steps are not equal)
drop = [None]
for i in range(1, len(summary)):
    fall = summary["WCSS"][i - 1] - summary["WCSS"][i]
    extra = summary["K"][i] - summary["K"][i - 1]
    drop.append(fall / extra)
summary["WCSS_drop_per_cluster"] = drop
summary.to_csv(out / "kmeans_summary.csv", index=False)
print(summary.round(3).to_string(index=False))

# elbow: WCSS stops falling fast after K = 10-15
# silhouette: highest at K = 5, but K = 10 is within the sampling noise of it
# K = 10 is at the elbow, has an almost equal silhouette and no very small cluster
CHOSEN_K = 10
with open(out / "chosen_K.json", "w") as f:
    json.dump({"K": CHOSEN_K}, f, indent=2)
print("chosen K:", CHOSEN_K)
