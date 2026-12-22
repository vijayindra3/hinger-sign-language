#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

extract_landmarks.py - Task 5: converting the hand images into feature vectors.
Every image in data/images/<letter>/ is passed to MediaPipe Hand Landmarker,
which returns 21 hand landmarks (x, y, z). Each image becomes one row in
data/csv/cw_data.csv: sample_id, x_0 ... z_20, target.
Images with no detected hand get 63 zeros and are removed later in Task 6.

@author: Group D01 (four-person team)
@date:   25/11/2026
"""
import os
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

dataset_path = "data/images"
model_path = "models/hand_landmarker.task"
csv_path = "data/csv/cw_data.csv"
landmarks_num = 21

def load_detector():
    """Loads the MediaPipe hand model. One hand only, because each photo shows just the right hand."""
    
    base = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(base_options=base, num_hands=1)
    detector = vision.HandLandmarker.create_from_options(options)
    return detector

def get_features(detector, image_path):
    """Returns the 63 landmark points for image that are x,y,z values for 21 points
       Returns 63 zero values if no hand is detected"""

    image = mp.Image.create_from_file(image_path)
    result = detector.detect(image)
    
    if len(result.hand_landmarks) == 0:
        return [0.0] * 63
    
    hand = result.hand_landmarks[0]
    features = []
    for point in hand:
        features.append(point.x)
        features.append(point.y)
        features.append(point.z)
    
    return features

def column_names():
    """Constructs the column names"""
    
    columns = ["sample_id"]
    for i in range(landmarks_num):
        columns.append(f"x_{i}")
        columns.append(f"y_{i}")
        columns.append(f"z_{i}")
    columns.append("target")

    print("Number of column names: ", len(columns))
    return columns

def main():
    """ Gathers the landmarks from every image and save them to csv file"""
    
    detector = load_detector()
    rows = []
    no_hand = []

    for letter in sorted(os.listdir(dataset_path)):
        letter_folder = os.path.join(dataset_path, letter)
        # skip anything that isn't a letter folder (like the .DS_Store file on Mac)
        if not os.path.isdir(letter_folder):
            continue
        
        for filename in sorted(os.listdir(letter_folder)):
            # only read the .jpg files and skip any other files
            if not filename.endswith(".jpg"):
                continue
            
            image_path = os.path.join(letter_folder, filename)
            features = get_features(detector, image_path)
            
            sample_id = filename[:-4]
            row = [sample_id] + features + [letter]
            rows.append(row)
            
            # keep track of images where MediaPipe found no hand, so it's easier to remove them later
            if features == [0.0] * 63:
                no_hand.append(sample_id)
    
    df = pd.DataFrame(rows, columns = column_names())
    df.to_csv(csv_path, index=False)
    
    print("Saved table with shape: ", df.shape)
    print(df.head())

    print("Total photos processed: ", len(rows))
    print("Numbers in one row:", len(rows[0]))
    print("Example row start: ", rows[0][:4])
    print("No hand found in:", len(no_hand), "photos - ", no_hand) 

if __name__ == "__main__":
    main()
