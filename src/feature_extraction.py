
import cv2
import mediapipe as mp
import os
import csv

from pathlib import Path

# __define-ocg__: Extract normalized hand landmarks from gesture images.

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "Dataset" / "raw"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "landmarks.csv"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

mp_hands = mp.solutions.hands

# Create output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 21 landmarks x 3 coordinates = 63 features
feature_columns = []

for i in range(21):
    feature_columns.extend([
        f"x{i}", f"y{i}", f"z{i}"
    ])

feature_columns.append("label")

all_rows = []
total_images = 0
successful_images = 0
failed_images = 0

print("=" * 50)
print("SIGN LANGUAGE FEATURE EXTRACTION")
print("=" * 50)

if not DATASET_PATH.exists():
    print("Dataset folder not found!")
    print("Expected path:", DATASET_PATH)
    raise SystemExit(1)

with mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
) as hands:

    gesture_folders = sorted(
        [p for p in DATASET_PATH.iterdir() if p.is_dir()],
        key=lambda p: int(p.name) if p.name.isdigit() else 999
    )

    for folder in gesture_folders:

        if not folder.name.isdigit():
            continue

        label = int(folder.name)

        image_files = [
            p for p in folder.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        print(f"\nProcessing Gesture {label}...")
        print("Images found:", len(image_files))

        for image_path in image_files:

            total_images += 1

            image = cv2.imread(str(image_path))

            if image is None:
                failed_images += 1
                continue

            rgb_image = cv2.cvtColor(
                image, cv2.COLOR_BGR2RGB
            )

            results = hands.process(rgb_image)

            if not results.multi_hand_landmarks:
                failed_images += 1
                continue

            hand_landmarks = results.multi_hand_landmarks[0]

            landmarks = []

            for landmark in hand_landmarks.landmark:
                landmarks.append([
                    landmark.x,
                    landmark.y,
                    landmark.z
                ])

            # Normalize coordinates relative to wrist
            wrist = landmarks[0]

            normalized = [
                [
                    point[0] - wrist[0],
                    point[1] - wrist[1],
                    point[2] - wrist[2]
                ]
                for point in landmarks
            ]

            # Scale coordinates consistently
            scale = max(
                max(abs(v) for point in normalized for v in point[:2]),
                1e-6
            )

            normalized = [
                [
                    point[0] / scale,
                    point[1] / scale,
                    point[2] / scale
                ]
                for point in normalized
            ]

            features = [
                value
                for point in normalized
                for value in point
            ]

            features.append(label)

            all_rows.append(features)
            successful_images += 1

        print(f"Gesture {label} completed.")

# Save extracted features
with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(feature_columns)
    writer.writerows(all_rows)

print("\n" + "=" * 50)
print("FEATURE EXTRACTION COMPLETED")
print("=" * 50)

print("Total images:", total_images)
print("Successfully extracted:", successful_images)
print("Failed images:", failed_images)
print("Total features per image: 63")
print("CSV saved at:", OUTPUT_FILE)
