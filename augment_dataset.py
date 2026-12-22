import os
import cv2
import numpy as np


dataset_dir = "dataset"
categories = [
    "coconut_husk",
    "banana_pseudostem",
    "rice_straw",
    "sugarcane_bagasse"
]

def augment_image(img):
    augmented_images = []
    h, w = img.shape[:2]

    # 1. ഹൊറിസോണ്ടൽ ഫ്ലിപ്പ് (തിരിച്ചിടുന്നത്)
    augmented_images.append(cv2.flip(img, 1))

    # 2. ചെറിയ റൊട്ടേഷൻ (+15 ഡിഗ്രി)
    M1 = cv2.getRotationMatrix2D((w // 2, h // 2), 15, 1.0)
    augmented_images.append(cv2.warpAffine(img, M1, (w, h)))

    # 3. ചെറിയ റൊട്ടേഷൻ (-15 ഡിഗ്രി)
    M2 = cv2.getRotationMatrix2D((w // 2, h // 2), -15, 1.0)
    augmented_images.append(cv2.warpAffine(img, M2, (w, h)))

    # 4. വെളിച്ചം കൂട്ടുന്നത് (Brightness +)
    bright = cv2.convertScaleAbs(img, alpha=1.2, beta=30)
    augmented_images.append(bright)

    # 5. വെളിച്ചം കുറയ്ക്കുന്നത് (Brightness -)
    dark = cv2.convertScaleAbs(img, alpha=0.8, beta=-20)
    augmented_images.append(dark)

    return augmented_images

for category in categories:
    folder_path = os.path.join(dataset_dir, category)
    if not os.path.exists(folder_path):
        print(f"ഫോൾഡർ കണ്ടില്ല: {folder_path}")
        continue

    files = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')) and not f.startswith("aug_")
    ]

    count = 0
    for filename in files:
        img_path = os.path.join(folder_path, filename)
        img = cv2.imread(img_path)

        if img is None:
            continue

        base_name = os.path.splitext(filename)[0]
        aug_list = augment_image(img)

        for idx, aug_img in enumerate(aug_list):
            new_name = f"aug_{base_name}_{idx + 1}.jpg"
            new_path = os.path.join(folder_path, new_name)
            cv2.imwrite(new_path, aug_img)
            count += 1

    print(f"{category}: പുതുതായി {count} ചിത്രങ്ങൾ ഉണ്ടാക്കി!")

print("എല്ലാ ഫോൾഡറുകളിലും Data Augmentation പൂർത്തിയായി!")