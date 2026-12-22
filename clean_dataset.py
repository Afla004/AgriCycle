import os
import tensorflow as tf

dataset_dir = "dataset"
removed_count = 0

for root, dirs, files in os.walk(dataset_dir):
    for file in files:
        file_path = os.path.join(root, file)
        try:
            # TensorFlow-ന് ഈ ചിത്രം വായിക്കാൻ പറ്റുമോ എന്ന് ചെക്ക് ചെയ്യുന്നു
            raw_bytes = tf.io.read_file(file_path)
            img = tf.io.decode_image(raw_bytes, channels=3)
        except Exception as e:
            print(f"പ്രശ്നമുള്ള ഫയൽ ഒഴിവാക്കി: {file_path}")
            os.remove(file_path)
            removed_count += 1

print(f"\nക്ലീനിംഗ് കഴിഞ്ഞു! ആകെ {removed_count} പ്രശ്നമുള്ള ഫയലുകൾ നീക്കം ചെയ്തു.")