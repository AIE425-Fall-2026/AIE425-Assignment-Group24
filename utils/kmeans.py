"""
AIE425 Assignment 1 - Group 24
Author: Ahmed Marwan Salman Hussien (222100171)   Track: C
File: utils/kmeans.py - user features, z-score, K-means, WCSS and silhouette
Imported by the other scripts, not run on its own
"""

import numpy as np


def user_features(train):
    # X_u = [mean rating, log(1 + number of ratings), rating std], training data only
    ratings = train.groupby("user_id")["rating"]
    mean = ratings.mean()                      # r_u
    n = ratings.count()                        # n_u
    std = ratings.std(ddof=0)                  # s_u, divide by n

    features = np.column_stack([mean, np.log(1 + n), std])
    users = mean.index.values
    return features, users


def zscore(X):
    # z = (x - mu) / sigma
    N = len(X)
    mu = X.sum(axis=0) / N
    sigma = np.sqrt(((X - mu) ** 2).sum(axis=0) / N)
    z = (X - mu) / sigma
    return z, mu, sigma


def distance_matrix(X, centroids):
    # Euclidean distance d = sqrt(sum (x - c)^2) between every user and every centroid
    d = np.zeros((len(X), len(centroids)))
    for j in range(len(centroids)):
        d[:, j] = np.sqrt(((X - centroids[j]) ** 2).sum(axis=1))
    return d


def sse(X, labels, centroids):
    # WCSS = J = sum over clusters j of sum ||x - mu_j||^2
    total = 0
    for j in range(len(centroids)):
        members = X[labels == j]
        total = total + ((members - centroids[j]) ** 2).sum()
    return total


def kmeans(X, K, seed, n_init=10, max_iter=300, init=None):
    # Step 1: choose the number of clusters K  (given as K)
    rng = np.random.default_rng(seed)
    best = None

    for run in range(n_init):
        # Step 2: randomly initialize K centroids (K random users)
        if init is not None:
            centroids = np.array(init, dtype=float)
        else:
            centroids = X[rng.choice(len(X), size=K, replace=False)].copy()

        for it in range(max_iter):
            # Step 3: distance between every user and every centroid
            d = distance_matrix(X, centroids)

            # Step 4: assign each user to the nearest centroid
            labels = d.argmin(axis=1)          # a tie goes to the first cluster

            # Step 5: new centroid = mean of the users in that cluster
            new_centroids = centroids.copy()
            for j in range(K):
                members = X[labels == j]
                if len(members) > 0:           # an empty cluster keeps its old centroid
                    new_centroids[j] = members.sum(axis=0) / len(members)

            # Step 6: repeat steps 3-5 until the centroids stop changing
            #         or the maximum number of iterations is reached
            moved = np.abs(new_centroids - centroids).max()
            centroids = new_centroids
            if moved < 1e-9:
                break

        # Step 7: measure the SSE of this run
        error = sse(X, labels, centroids)

        # Step 8: repeat with different random starts, keep the lowest SSE
        if best is None or error < best[2]:
            best = (labels, centroids, error)
        if init is not None:
            break                              # fixed start -> one run only

    return best


def silhouette(X, labels, sample_size, seed):
    # s(i) = (b - a) / max(a, b)
    # a = mean distance to the users in its own cluster
    # b = mean distance to the users of the nearest other cluster
    # done on a fixed random sample of users
    rng = np.random.default_rng(seed)
    if sample_size < len(X):
        idx = rng.choice(len(X), size=sample_size, replace=False)
        X = X[idx]
        labels = labels[idx]

    clusters = np.unique(labels)
    scores = []
    for i in range(len(X)):
        d = np.sqrt(((X - X[i]) ** 2).sum(axis=1))
        own = labels == labels[i]
        if own.sum() <= 1:
            scores.append(0.0)                 # alone in its cluster -> s = 0
            continue
        a = d[own].sum() / (own.sum() - 1)     # minus itself (distance 0)
        b = None
        for c in clusters:
            if c == labels[i]:
                continue
            other = labels == c
            m = d[other].sum() / other.sum()
            if b is None or m < b:
                b = m
        scores.append((b - a) / max(a, b))
    return sum(scores) / len(scores)
