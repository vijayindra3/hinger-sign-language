#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

data_analysis.py - Task 6 (part 1): describing the landmark data.
Loads data/csv/cw_data.csv and describes it with numbers and charts.
Charts are saved in the figures/ folder.

@author: Group D01 (four-person team)
@date:   25/11/2026
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

csv_path = "data/csv/cw_data.csv"
figures_path = "figures"

def load_data():
    """Loads the csv landmarks file into a pandas table"""
    df = pd.read_csv(csv_path)
    return df

def table_info(df):
    """Prints the size of table and any missing values it might have"""
    print("Shape (rows, columns):", df.shape)
    print(df.head())
    print("Total missing values:", df.isna().sum().sum())
 
def plot_class_distribution(df):
    """Counts the number of images for each letter and makes a bar graph"""
    counts = df["target"].value_counts().sort_index()
    print("Images per letter:", counts)
    
    counts.plot(kind="bar")
    plt.title("Number of images per letter")
    plt.xlabel("Letter")
    plt.ylabel("Number of images")
    plt.savefig(figures_path + "/class_distribution.png")
    plt.show()
    
def check_duplicates_and_zeros(df):
    """Checks the number of rows with same or no landmark values"""
    feature_cols = df.columns[1:-1]
    print("Number of feature columns:", len(feature_cols))
    
    duplicates = df.duplicated(subset=feature_cols).sum()
    print("Duplicate rows:", duplicates)
    
    zero_rows = (df[feature_cols] == 0).all(axis=1).sum()
    print("Rows with all zeros (no hand found): ", zero_rows)
    
def plot_value_ranges(df):
    """Shows smallest and biggest x,y,z values and draws a boxplot of each"""
    feature_cols = df.columns[1:-1]
    x_cols = feature_cols[0::3]
    y_cols = feature_cols[1::3]
    z_cols = feature_cols[2::3]
    
    for name, cols in [("x", x_cols), ("y", y_cols), ("z", z_cols)]:
        print(name, "min:", round(df[cols].min().min(),3), "max:", round(df[cols].max().max(), 3))
        
    all_x = df[x_cols].values.flatten()
    all_y = df[y_cols].values.flatten()
    all_z = df[z_cols].values.flatten()
    
    plt.boxplot([all_x, all_y, all_z], tick_labels=["x", "y", "z"])
    plt.title("Range of landmark values (x,y,z)")
    plt.ylabel("Value")
    plt.savefig(figures_path + "/value_ranges.png")
    plt.show()
    
def plot_wrist_positions(df):
    """Plots where wrist (landmark 0) is in every image to show hands are at different positions."""
    plt.scatter(df["x_0"], df["y_0"], alpha = 0.5, s = 15)
    plt.xlim(0,1)
    plt.ylim(1,0)
    plt.title("Wrist position (landmark 0) in all images")
    plt.xlabel("x (0 = left, 1 = right)")
    plt.ylabel("y (0 = top, 1 = bottom)")
    plt.savefig(figures_path + "/wrist_positions.png")
    plt.show()
    
    print ("Wrist x from", round(df["x_0"].min(), 3), "to", round(df["x_0"].max(), 3))
    print ("Wrist y from", round(df["y_0"].min(), 3), "to", round(df["y_0"].max(), 3))
    print("Letters with wrist on the right (x > 0.7):")
    print(df[df["x_0"] > 0.7]["target"].value_counts())
    
def plot_hand_sizes(df):
    """Hand size = distance from the wrist (0) to the middle knuckle (9)."""
    dx = df["x_9"] - df["x_0"]
    dy = df["y_9"] - df["y_0"]
    hand_size = np.sqrt(dx ** 2 + dy ** 2)
    # no-hand rows have size 0 and gave "inf", so they're left out of the numbers (still in the chart)
    real_sizes = hand_size[hand_size > 0]
    
    print("Hand size from", round(real_sizes.min(), 3), "to", round(real_sizes.max(), 3))
    print("Biggest hand is", round(real_sizes.max() / real_sizes.min(), 1), "times the smallest")
    
    plt.hist(hand_size, bins = 20)
    plt.title("Hand size in all images")
    plt.xlabel("Palm length (wrist to landmark 9)")
    plt.ylabel("Number of images")
    plt.savefig(figures_path + "/hand_sizes.png")
    plt.show()
    
def plot_correlations(df):
    """Draws a heatmap of correlations between all the features and counts strongly correlated pairs"""
    feature_cols = df.columns[1:-1]
    corr = df[feature_cols].corr()
    
    plt.figure(figsize = (9,8))
    plt.imshow(corr, cmap = "coolwarm", vmin = -1, vmax = 1)
    plt.colorbar(label="Correlation")
    plt.title("Correlation between the 63 landmark features")
    plt.savefig(figures_path + "/correlation_heatmap.png")
    plt.show()
    
    strong_pairs = 0
    for i in range(len(feature_cols)):
        for j in range(i+1, len(feature_cols)):
            if abs(corr.iloc[i,j]) > 0.8:
                strong_pairs = strong_pairs + 1
                
    total_pairs = len(feature_cols) * (len(feature_cols) - 1) // 2
    print ("Strongly correlated pairs (|r| > 0.8):", strong_pairs, "out of", total_pairs)
    
def main():
    """Main function to run the analysis"""
    df = load_data()
    table_info(df)
    plot_class_distribution(df)
    check_duplicates_and_zeros(df)
    plot_value_ranges(df)
    plot_wrist_positions(df)
    plot_hand_sizes(df)
    plot_correlations(df)
    
if __name__ == "__main__":
    main()
