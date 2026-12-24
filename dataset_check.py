
import os

# __define-ocg__: Verify all gesture dataset folders.
varOcg = "dataset/raw"

image_extensions = (".jpg", ".jpeg", ".png")

print("=" * 45)
print(" SIGN LANGUAGE DATASET VERIFICATION ")
print("=" * 45)

total_images = 0

if not os.path.exists(varOcg):
    print("\nDataset folder not found!")
    print("Please check the dataset/raw path.")
else:
    for folder in sorted(os.listdir(varOcg)):
        folder_path = os.path.join(varOcg, folder)

        if os.path.isdir(folder_path):
            images = [
                file for file in os.listdir(folder_path)
                if file.lower().endswith(image_extensions)
            ]

            count = len(images)
            total_images += count

            print(f"Gesture {folder}: {count} images")

    print("-" * 45)
    print(f"Total images: {total_images}")
    print("Dataset verification completed!")
