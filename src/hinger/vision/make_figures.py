#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Task 6 (extra): makes the 3 photo figures used on the poster and slides:
one photo per letter A-Z, the 5 photos with no hand found, and one photo with
its 21 MediaPipe landmarks drawn on. Needs the photos in data/images/<letter>/.
Saves them in the figures/ folder.

@author: Group D01 (four-person team)
@date:   05/12/2026
"""

import glob
import os

import cv2
import numpy as np

from hinger.vision.extract_landmarks import load_detector, get_features

my_id = "member3"
letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
no_hand = ["C/member1_C_10", "E/member4_E_5", "M/member1_M_7",
           "S/member4_S_6", "T/member1_T_10"]

# lines between the 21 points (thumb, 4 fingers, palm)
hand_lines = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
              (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def read_photo(path, size=256):
    """Reads a photo and makes it size x size pixels."""
    img = cv2.imread(path)
    return cv2.resize(img, (size, size))


def add_label(img, text):
    """Writes a letter in the top-left corner of a photo."""
    # white outline then black text, so it shows on any background
    cv2.putText(img, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 6)
    cv2.putText(img, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    return img


def make_grid(images, rows, cols, path):
    """Puts the photos in a grid (empty spaces stay white) and saves it."""
    blank = np.full((256, 256, 3), 255, np.uint8)
    while len(images) < rows * cols:
        images.append(blank)
    lines = [np.hstack(images[r * cols:(r + 1) * cols]) for r in range(rows)]
    cv2.imwrite(path, np.vstack(lines))
    print("saved", path)


def letters_figure():
    """One of my photos for each letter A-Z."""
    images = []
    for letter in letters:
        path = sorted(glob.glob(f"data/images/{letter}/{my_id}_{letter}_*.*"))[0]
        images.append(add_label(read_photo(path), letter))
    make_grid(images, 4, 7, "figures/fig_A_to_Z.png")


def no_hand_figure():
    """The 5 photos where MediaPipe found no hand."""
    images = []
    for name in no_hand:
        path = glob.glob(f"data/images/{name}.*")[0]
        images.append(add_label(read_photo(path), name[0]))
    make_grid(images, 1, 5, "figures/fig_no_hand.png")


def landmarks_figure():
    """My B photo with its 21 landmarks and their numbers drawn on."""
    detector = load_detector()
    path = sorted(glob.glob(f"data/images/B/{my_id}_B_*.*"))[0]
    features = get_features(detector, path)
    size = 768
    img = read_photo(path, size)
    # x and y are 0-1, so multiply by the image size to get pixels
    points = [(int(features[i * 3] * size), int(features[i * 3 + 1] * size)) for i in range(21)]
    for a, b in hand_lines:
        cv2.line(img, points[a], points[b], (255, 255, 255), 3)
    for i, p in enumerate(points):
        cv2.circle(img, p, 9, (0, 0, 255), -1)
        cv2.putText(img, str(i), (p[0] + 10, p[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.imwrite("figures/fig_landmarks.png", img)
    print("saved figures/fig_landmarks.png from", path)


def main():
    """Makes all 3 figures."""
    os.makedirs("figures", exist_ok=True)
    letters_figure()
    no_hand_figure()
    landmarks_figure()


if __name__ == "__main__":
    main()
