#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

clean_data.py - Task 6 (part 2): cleaning the landmark data.
Reads data/csv/cw_data.csv, removes rows where no hand was found and
duplicate rows, encodes the letters as numbers, and saves the result
to data/csv/cw_data_clean.csv.

@author: Group D01 (four-person team)
@date:   27/11/2026
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder

csv_in = "data/csv/cw_data.csv"
csv_out = "data/csv/cw_data_clean.csv"

def remove_no_hand_rows(df):
    """Removes the rows where MediaPipe couldn't detect any hand (all 63 values were 0)"""
    feature_cols = df.columns[1:-1]
    zero_rows = (df[feature_cols] == 0).all(axis = 1)
    print("Rows with no hand (removed):", zero_rows.sum())
    df = df[~zero_rows]
    return df

def remove_duplicates(df):
    """ Removes any rows that are same (have same 63 values)"""
    feature_cols = df.columns[1:-1]
    rows_before = len(df)
    df = df.drop_duplicates(subset = feature_cols)
    removed = rows_before - len(df)
    print("Duplicate rows removed:", removed)
    return df

def encode_labels(df):
    """Turns the letters into numbers (A=0 ... Z=25) in a new label column."""
    encoder = LabelEncoder()
    df["label"] = encoder.fit_transform(df["target"])
    mapping = dict(zip(encoder.classes_, range(len(encoder.classes_))))
    print("Letter to number mapping:", mapping)
    return df

def main():
    """Main function for running the data cleaning functions"""
    df = pd.read_csv(csv_in)
    print("Rows before cleaning:", len(df))
    
    # no-hand rows first, otherwise the zero rows count as duplicates and one stays in
    df = remove_no_hand_rows(df)
    print("Rows after removing no hand rows:", len(df))
    
    df = remove_duplicates(df)
    print("Rows after removing duplicates:", len(df))
    
    df = encode_labels(df)
    print("Columns now:", df.shape[1])
    df.to_csv(csv_out, index = False)
    print("Saved clean data to", csv_out)
    print("Final shape:", df.shape)
    
if __name__ == "__main__":
    main()
