#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

sign_reader.py - Task 8: reads the ASL letter from a photo file or the camera,
for the human's turn in sign_game.py.
Same steps as training: landmarks -> normalise_hand() -> 60 numbers -> SVM model.

@author: Group D01 (four-person team)
@date:   03/12/2026
"""

from hinger.vision.extract_landmarks import load_detector, get_features
from hinger.vision.preprocess import normalise_hand
import pickle
import cv2
import os

model_path = "models/svm_model.pkl"
snapshot_path = "data/snapshot.jpg"
# loaded on the first get_move() call, then kept in memory
detector = None
model = None

def image_to_features(detector, image_path):
    """Turns one image into the 60 normalised numbers the model needs. Returns None if no hand is found."""
    features = get_features(detector, image_path)
        
    # no hand found (63 zeros)
    if features == [0.0] * 63:
        return None
    
    hand = normalise_hand(features)
    return hand[3:]

def load_model():
    """Loads the SVM model (only once)."""
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return model

def predict_letter(model, numbers):
    """Gives the 60 numbers to the model and returns the predicted letter (A-Z) as a string."""
    letter = model.predict([numbers])[0]
    return str(letter)

def take_snapshot():
    """Camera preview; ENTER saves a photo, ESC cancels. Returns the photo path or None."""
    camera = cv2.VideoCapture(0)
    print("Show your sign. Press ENTER to take the photo, ESC to cancel.")
    photo_taken = False

    failed = 0
    while True:
        ok, frame = camera.read()
        if not ok:
            failed = failed + 1
            if failed > 50:
                print("The camera is not working.")
                break
            cv2.waitKey(100)
            continue
        
        # square crop, same shape as the 256x256 training photos
        height, width = frame.shape[:2]
        side = min(height, width)
        left = (width - side) // 2
        frame = frame[:, left:left + side]
        
        # mirrored preview only - the saved photo isn't flipped
        cv2.imshow("Hinger - show your sign", cv2.flip(frame, 1))
        key = cv2.waitKey(1)
        if key == 13:
            cv2.imwrite(snapshot_path, frame)
            photo_taken = True
            break
        if key == 27:
            break

    camera.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)

    if photo_taken:
        return snapshot_path
    return None

def get_move():
    """Human's move: type a photo file name, or press ENTER for the camera.
    Returns the letter, or None if no photo or no hand."""    
    global detector, model
    if model is None:
        print("Loading the hand detector and the model (only once)...")
        detector = load_detector()
        model = load_model()

    choice = input("Type an image file name, or press ENTER to use the camera: ")

    if choice == "":
        path = take_snapshot()
        if path is None:
            return None
    else:
        path = choice
        if not os.path.exists(path):
            print("File not found:", path)
            return None

    numbers = image_to_features(detector, path)
    if numbers is None:
        print("No hand found. Keep your whole hand and wrist in view.")
        return None

    letter = predict_letter(model, numbers)
    return letter

def main():
    """Tests get_move() for 3 turns, like 3 human turns in the game."""
    for turn in range(3):
        print("\n--- Turn", turn + 1, "---")
        letter = get_move()
        print("get_move() returned:", letter)
    
if __name__ == "__main__":
    main()
