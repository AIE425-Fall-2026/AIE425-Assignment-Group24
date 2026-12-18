# AIE425-Assignment-Group24

Group 24: Ahmed Marwan Salman Hussien (222100171), Wael Ahmed Mohamed Maamon Elzuhairy (222101888), Mohamed Yasser Mohamed Hamdy Fares (222101451)

**AIE425 Intelligent Recommender Systems, Fall Semester 26/27. Assignment 1: Neighborhood CF & Clustering in CF**
Instructor: Prof. Samy Ghoniemy

| Student ID | Name | Track | Parts led |
|---|---|---|---|
| 222101888 | Wael Ahmed Mohamed Maamon Elzuhairy | A | Section 1 Part 1; Section 3 Part 3 |
| 222101451 | Mohamed Yasser Mohamed Hamdy Fares | B | Section 1 Part 2; Section 3 Part 2 |
| 222100171 | Ahmed Marwan Salman Hussien (team leader) | C | Section 2 Part 1; Section 3 Part 1 |
| all three | Whole group | D | Section 2 Part 2; Section 3 Part 4, all other requirements, integration, formatting, quality check and final upload |

## Dataset

**Goodbooks-10k** (Zajac, 2017), file `ratings.csv`: explicit book ratings on a 1–5 scale.

| | |
|---|---|
| Source | https://github.com/zygmuntz/goodbooks-10k |
| Ratings | 5,976,479 |
| Users | 53,424 |
| Books | 10,000 |
| Density | 1.12% (sparsity 98.88%) |
| Ratings per user | 19–200 (median 111) |
| Ratings per book | 8–22,806 (median 248) |

The full dataset is used with no sampling. **The file is included in this repository** at `dataset/raw/ratings.csv` (72 MB).
If it is missing, `python -m dataset.download_data` downloads it from the source above into the same place.

## Setup

Python 3.12 or newer (tested with Python 3.13.2), run from Visual Studio Code. From the project folder:

```
python -m venv .venv
.venv\Scripts\activate          (Windows)      source .venv/bin/activate   (macOS / Linux)
pip install -r requirements.txt
```

Only pandas, NumPy, SciPy (sparse matrix storage only) and Matplotlib are used. Similarity, discounting, prediction,
K-means, silhouette and all metrics are written by us from the lecture equations. No machine-learning library is used.

## How to run

Run everything in the right order with one command from the project folder:

```
python run_all.py
```

It takes about 45 minutes on a laptop, most of it K-means and the user-based case studies. Each step can also be run on its own as a module, in this order,
because later steps read the result files of earlier ones. All paths are relative (`utils/config.py`) and every random step uses seed **425**.

| # | Command | What it does | Outputs |
|---|---|---|---|
| 0 | `python -m dataset.download_data` | Downloads `ratings.csv` only if it is missing | `dataset/raw/` |
| 1 | `python -m utils.data_io` | Cleans the data, makes the 80/20 train/test and 64/16 train_fit/val splits, picks the 30 target users | `dataset/processed/`, `results/common/` |
| 2 | `python -m utils.tests.check_split` | 20 checks on the split | `results/common/` |
| 3 | `python -m section1_statistical_analysis.s1p1_rating_distribution` | S1 Part 1: rating distribution and user behaviour (R1) | `results/s1_distribution/` |
| 4 | `python -m section1_statistical_analysis.s1p2_corating` | S1 Part 2: co-rating evidence, cosine vs Jaccard (R2) | `results/s1_corating/` |
| 5 | `python -m section2_neighborhood_cf.user_based.s2p1_cs1_ranking_reversal` | S2 Part 1 Case study 1: similarity ranking reversal (R3) | `results/s2_user/` |
| 6 | `python -m section2_neighborhood_cf.significance_weighting.s2p1_cs2_discount_factor` | S2 Part 1 Case study 2: the discount factor (R4) | `results/s2_user/` |
| 7 | `python -m section2_neighborhood_cf.user_based.s2p1_cs3_neighborhood_size` | S2 Part 1 Case study 3: neighborhood size, writes `best_config.json` | `results/s2_user/` |
| 8 | `python -m section3_clustering_cf.kmeans.s3p1_kmeans_clustering` | S3 Part 1: K-means, WCSS, silhouette, choice of K (R6) | `results/s3_kmeans/` |
| 9 | `python -m section3_clustering_cf.kmeans.s3p1_cluster_cf` | S3 Part 1: CF inside clusters vs global CF | `results/s3_kmeans/` |
| 10 | `python -m section3_clustering_cf.kmeans.s3p1_q3_2_same_cluster` | Evidence for Q3.2 | `results/s3_kmeans/` |
| 11 | `python -m section2_neighborhood_cf.item_based.s2p2_cs1_adjusted_cosine` | S2 Part 2 Case study 1: adjusted cosine, item vs user CF (R5) | `results/s2_item/` |
| 12 | `python -m section2_neighborhood_cf.item_based.s2p2_questions_support` | Evidence for Q2.9 and Q2.10 | `results/s2_item/` |
| 13 | `python -m section2_neighborhood_cf.significance_weighting.s2p2_cs2_item_discount` | S2 Part 2 Case study 2: item-based significance weighting (R4, R5) | `results/s2_item_discount/` |
| 14 | `python -m section2_neighborhood_cf.significance_weighting.s2p2_consolidated_table` | Section TWO consolidated comparison table | `results/s2_consolidated/` |
| 15 | `python -m section3_clustering_cf.neighbor_preservation.s3p2_missing_neighbors` | S3 Part 2: NP@10, lowest-NP users, boundary relaxation (R7) | `results/s3_neighbor_preservation/` |
| 16 | `python -m section3_clustering_cf.complexity.s3p3_complexity_counts` | S3 Part 3: comparison counts, memory, imbalance (R8) | `results/s3_complexity/` |
| 17 | `python -m section3_clustering_cf.complexity.s3p3_complexity_runtime` | S3 Part 3: measured similarity and prediction time (R8) | `results/s3_complexity/` |
| 18 | `python -m section3_clustering_cf.complexity.s3p4_r9_final_comparison` | S3 Part 4: final comparison table (R9) | `results/s3_final/` |

Measured times change a little on every run and on every machine. All other numbers are the same on every run.

## Repository structure

```
AIE425-Assignment-Group24/
├── dataset/                       raw/ratings.csv, download_data.py; processed/ is made by step 1
├── section1_statistical_analysis/ s1p1_rating_distribution.py, s1p2_corating.py
├── section2_neighborhood_cf/
│   ├── user_based/                user_cf.py, s2p1_cs1_ranking_reversal.py, s2p1_cs3_neighborhood_size.py
│   ├── item_based/                item_cf.py, item_cf_discount.py, user_cf_fast.py, s2p2_cs1_adjusted_cosine.py, s2p2_questions_support.py
│   └── significance_weighting/    s2p1_cs2_discount_factor.py, s2p2_cs2_item_discount.py, s2p2_consolidated_table.py
├── section3_clustering_cf/
│   ├── kmeans/                    s3p1_kmeans_clustering.py, s3p1_cluster_cf.py, s3p1_q3_2_same_cluster.py
│   ├── neighbor_preservation/     s3p2_missing_neighbors.py
│   └── complexity/                s3p3_complexity_counts.py, s3p3_complexity_runtime.py, s3p4_r9_final_comparison.py
├── utils/                         config, data loading and splitting, similarity, prediction, metrics, K-means
├── results/                       every table and plot used in the report
├── report/                        AIE425_Assignment 1_Group24_Report (PDF and Word)
├── run_all.py
├── README.md
└── requirements.txt
```

## Required results (spec section 8)

| Output | Where |
|---|---|
| R1 Dataset profile | `results/s1_distribution/` |
| R2 Similarity counterexamples | `results/s1_corating/` |
| R3 User-based CF | `results/s2_user/` |
| R4 Significance weighting | `results/s2_user/`, `results/s2_item_discount/`, `results/s2_consolidated/` |
| R5 Item-based CF | `results/s2_item/`, `results/s2_item_discount/` |
| R6 K-means evaluation | `results/s3_kmeans/` |
| R7 Neighbor preservation | `results/s3_neighbor_preservation/` |
| R8 Computational efficiency | `results/s3_complexity/` |
| R9 Final comparison | `results/s3_final/r9_final_comparison.csv` |
| R10 Final recommendation | report, Section THREE Part 4: global user-based CF, mean-centered cosine, β = 40, k = 40 |

## Conventions

- A missing rating is never treated as 0. Undefined similarities are NaN and skipped. A pair with no usable neighbor gets no prediction and counts against coverage.
- MAE and RMSE use successful predictions only and are always reported next to coverage. Comparisons on common test pairs are reported separately.
- Mean-centered cosine uses each user's mean over all training ratings. Pearson uses means over co-rated items only. Adjusted cosine centers by the user mean.
- Predictions are clipped to [1, 5].

## Use of AI assistance

Declared in the report, section "References and Acknowledgment of External Assistance".
