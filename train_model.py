import os
import json
import tensorflow as tf
from tensorflow.keras import layers, models

# സെറ്റിംഗ്സ്
dataset_dir = "dataset"
img_height = 180
img_width = 180
batch_size = 32

print("ഡാറ്റാസെറ്റ് ലോഡ് ചെയ്യുന്നു...")

# 1. ട്രെയിനിംഗ് ഡാറ്റ (80%)
train_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

# 2. വാലിഡേഷൻ ഡാറ്റ (20%)
val_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

class_names = train_ds.class_names
print("തിരിച്ചറിയേണ്ട വിഭാഗങ്ങൾ (Classes):", class_names)

# ക്ലാസ് പേരുകൾ ഒരു JSON ഫയലിൽ സേവ് ചെയ്യുന്നു (പിന്നീട് Django-യിൽ ഉപയോഗിക്കാൻ)
with open("class_names.json", "w") as f:
    json.dump(class_names, f)

# പെർഫോമൻസ് കൂട്ടാൻ
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# 3. CNN മോഡൽ ഉണ്ടാക്കുന്നു
num_classes = len(class_names)

model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(img_height, img_width, 3)),
    layers.Conv2D(16, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

print("AI മോഡൽ ട്രെയിനിംഗ് തുടങ്ങുന്നു...")

# 4. മോഡൽ ട്രെയിൻ ചെയ്യുന്നു (10 തവണ / epochs)
epochs = 10
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs
)

# 5. മോഡൽ സേവ് ചെയ്യുന്നു
model.save("agricycle_model.keras")
print("വിജയകരം! മോഡൽ 'agricycle_model.keras' എന്ന പേരിൽ സേവ് ചെയ്തു.")