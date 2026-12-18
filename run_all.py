"""
AIE425 Assignment 1 - Group 24
Author: Ahmed Marwan Salman Hussien (222100171), Wael Ahmed Mohamed Maamon Elzuhairy (222101888), Mohamed Yasser Mohamed Hamdy Fares (222101451)   Track: D
File: run_all.py - runs every script in the right order, later steps read the results of earlier ones
Run from the project folder: python run_all.py
"""

import subprocess
import sys
import time

STEPS = [
    "dataset.download_data",                                              # get ratings.csv if it is missing
    "utils.data_io",                                                      # clean, split, 30 target users
    "utils.tests.check_split",                                            # 20 checks on the split
    "section1_statistical_analysis.s1p1_rating_distribution",                             # S1 Part 1 (R1)
    "section1_statistical_analysis.s1p2_corating",                        # S1 Part 2 (R2)
    "section2_neighborhood_cf.user_based.s2p1_cs1_ranking_reversal",                    # S2 Part 1 Case study 1 (R3)
    "section2_neighborhood_cf.significance_weighting.s2p1_cs2_discount_factor",        # S2 Part 1 Case study 2 (R4)
    "section2_neighborhood_cf.user_based.s2p1_cs3_neighborhood_size",                    # S2 Part 1 Case study 3, best_config.json
    "section3_clustering_cf.kmeans.s3p1_kmeans_clustering",                    # S3 Part 1 K-means (R6)
    "section3_clustering_cf.kmeans.s3p1_cluster_cf",                           # S3 Part 1 clustered vs global CF
    "section3_clustering_cf.kmeans.s3p1_q3_2_same_cluster",                    # Q3.2 evidence
    "section2_neighborhood_cf.item_based.s2p2_cs1_adjusted_cosine",                     # S2 Part 2 Case study 1 (R5)
    "section2_neighborhood_cf.item_based.s2p2_questions_support",         # Q2.9 and Q2.10 evidence
    "section2_neighborhood_cf.significance_weighting.s2p2_cs2_item_discount",  # S2 Part 2 Case study 2 (R4, R5)
    "section2_neighborhood_cf.significance_weighting.s2p2_consolidated_table",   # Section TWO consolidated table
    "section3_clustering_cf.neighbor_preservation.s3p2_missing_neighbors",     # S3 Part 2 (R7)
    "section3_clustering_cf.complexity.s3p3_complexity_counts",               # S3 Part 3 counts and memory (R8)
    "section3_clustering_cf.complexity.s3p3_complexity_runtime",              # S3 Part 3 measured time (R8)
    "section3_clustering_cf.complexity.s3p4_r9_final_comparison",             # S3 Part 4 final table (R9)
]

for i, step in enumerate(STEPS, 1):
    print(f"\n===== step {i}/{len(STEPS)}: {step} =====", flush=True)
    start = time.time()
    result = subprocess.run([sys.executable, "-m", step])
    if result.returncode != 0:
        print(f"step {step} failed, stopping")
        sys.exit(1)
    print(f"done in {time.time() - start:.0f} s", flush=True)
print("\nall steps finished")
