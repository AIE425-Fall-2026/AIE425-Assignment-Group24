"""
AIE425 Assignment 1 - Group 24
Author: Ahmed Marwan Salman Hussien (222100171), Wael Ahmed Mohamed Maamon Elzuhairy (222101888), Mohamed Yasser Mohamed Hamdy Fares (222101451)   Track: D
File: dataset/download_data.py - download the Goodbooks-10k ratings into dataset/raw/ratings.csv
Run from the project folder: python -m dataset.download_data
"""

import urllib.request
from utils import config

if config.RAW_RATINGS.exists():
    print("ratings.csv is already there:", config.RAW_RATINGS)
else:
    config.RAW_RATINGS.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", config.DATASET_URL)
    urllib.request.urlretrieve(config.DATASET_URL, config.RAW_RATINGS)
    print("saved to", config.RAW_RATINGS)
