#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

preprocess.py - Task 6 (part 3): normalising the landmarks, outlier check and
feature exploration.
Reads data/csv/cw_data_clean.csv, moves every hand so the wrist is at (0,0,0)
and scales it so the palm length is 1, then saves data/csv/cw_data_norm.csv.
Also checks outliers, constant columns, correlations and PCA, and saves the
charts in the figures/ folder.

@author: Group D01 (four-person team)
@date:   01/12/2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

csv_in = "data/csv/cw_data_clean.csv"
csv_out = "data/csv/cw_data_norm.csv"
figures_path = "figures"

def normalise_hand(features):
    """Moves the wrist to (0,0,0) and scales the hand so the palm length is 1."""
    points = np.array(features).reshape(21,3)

    # wrist to (0,0,0) so hand position doesn't matter
    points = points - points[0]

    # palm length (wrist to knuckle 9), x and y only - z is just a guess
    dx = points[9][0]
    dy = points[9][1]
    palm_length = np.sqrt(dx**2 + dy**2)

    # same size for every hand
    points = points / palm_length

    return points.flatten()

def normalise_all(df):
    """Normalise all the hands in table"""
    feature_cols = df.columns[1:-2]
    new_rows =[]
    for i in range(len(df)):
        hand = df[feature_cols].iloc[i]
        new_hand = normalise_hand(hand)
        new_rows.append(new_hand)
        
    print ("Hands normalised:", len(new_rows))
    df_norm = df.copy()
    df_norm[feature_cols] = np.array(new_rows)
    return df_norm

def plot_before_after(df, df_norm, letter):
    """Generate a picture that shows before and after normalisation"""
    before = df[df["target"] == letter]
    after = df_norm[df_norm["target"] == letter]
    
    feature_cols = df.columns[1:-2]
    x_cols = feature_cols[0::3]
    y_cols = feature_cols[1::3]
    
    fig, (left, right) = plt.subplots(1,2, figsize = (10, 5))
    
    for i in range(len(before)):
        left.scatter(before[x_cols].iloc[i], before[y_cols].iloc[i], s=5, alpha = 0.4)
        right.scatter(after[x_cols].iloc[i], after[y_cols].iloc[i], s=5, alpha = 0.4)
                      
    left.set_title("Before Normalisation: " + letter)
    right.set_title("After Normalisation: " + letter)
    left.invert_yaxis()
    right.invert_yaxis()
    
    plt.savefig(f"{figures_path}/before_after_{letter}.png")
    plt.show()
    
def find_outliers(df_norm):
    """Finds hands whose shape is far from the typical hand of their own letter."""
    feature_cols = df_norm.columns[1:-2]
    distances = []
    
    for i in range(len(df_norm)):
        letter = df_norm["target"].iloc[i]
        same_letter = df_norm[df_norm["target"]==letter]
        typical_hand = same_letter[feature_cols].mean()
        hand = df_norm[feature_cols].iloc[i]
        distance = np.sqrt(((hand - typical_hand)**2).sum())
        distances.append(distance)
        
    result = df_norm[["sample_id", "target"]].copy()
    result["distance"] = distances
    print("Average distance from own letter:", round(result["distance"].mean(), 2))
    print(result.sort_values("distance", ascending = False).head(10))
    
def find_constant_columns(df_norm):
    """Find out any constant columns in our data"""
    feature_cols = df_norm.columns[1:-2]
    spread = df_norm[feature_cols].std()
    constant = spread[spread == 0]
    
    print("Constant columns:", list(constant.index))
    print("Useful feature columns:", len(feature_cols) - len(constant))
    
def count_correlations(df_norm):
    """Count correlated pairs after normalising"""
    feature_cols = df_norm.columns[4:-2]
    corr = df_norm[feature_cols].corr()
    n = len(feature_cols)
    strong = 0
    
    for i in range(n):
        for j in range(i+1, n):
            if abs(corr.iloc[i,j]) > 0.8:
                strong = strong + 1
                
    total_pairs = n * (n-1) // 2
    print("Strongly correlated pairs after normalising:", strong, "out of", total_pairs)
    
def explore_pca(df_norm):
    """Explore how many PCA components are needed to keep 95% of the information in the 60 useful features."""
    feature_cols = df_norm.columns[4:-2]
    pca = PCA()
    pca.fit(df_norm[feature_cols])
    
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    n_95 = (cumulative < 0.95).sum() + 1
    print("Component 1 alone keeps:", round(cumulative[0] * 100,1), "%")
    print("Components needed for 95%:", n_95, "out of", len(feature_cols))
    
    plt.plot(range(1, len(cumulative)+1), cumulative, marker = "o", markersize = 3)
    plt.axhline(0.95, color = "red", linestyle = "--")
    plt.xlabel("Number of components")
    plt.ylabel("Information kept")
    plt.title("PCA: how many components do we need?")
    plt.savefig(f"{figures_path}/pca_variance.png")
    plt.show()
    
def main():
    """Normalises all hands, saves the csv and runs the checks."""
    df = pd.read_csv(csv_in)
    df_norm = normalise_all(df)
    
    print ("Biggest wrist x:", df_norm["x_0"].abs().max())
    
    palm = np.sqrt(df_norm["x_9"]**2 + df_norm["y_9"]**2)
    print("Palm length min:", palm.min(), "max:", palm.max())
    
    df_norm.to_csv(csv_out, index = False)
    print("Saved:", csv_out, df_norm.shape)
    
    for letter in ["A", "J", "V"]:
        plot_before_after(df, df_norm, letter)
        
    find_outliers(df_norm)
    find_constant_columns(df_norm)
    count_correlations(df_norm)
    explore_pca(df_norm)
    
if __name__ == "__main__":
    main()
