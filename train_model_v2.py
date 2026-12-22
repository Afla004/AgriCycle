import os
import json
import tensorflow as tf
from tensorflow.keras import layers, models

# സെറ്റിംഗ്സ്
dataset_dir = "dataset"
img_height = 224  # MobileNetV2-ന് ഏറ്റവും അനുയോജ്യമായ സൈസ്
img_width = 224
batch_size = 32

print("ഡാറ്റാസെറ്റ് ലോഡ് ചെയ്യുന്നു...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

class_names = train_ds.class_names
print("തിരിച്ചറിയേണ്ട വിഭാഗങ്ങൾ:", class_names)

with open("class_names.json", "w") as f:
    json.dump(class_names, f)

# പെർഫോമൻസ് കൂട്ടാൻ
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# 1. Data Augmentation (Overfitting കുറയ്ക്കാൻ ട്രെയിനിംഗ് സമയത്ത് തന്നെ ചെറിയ മാറ്റങ്ങൾ വരുത്തുന്നു)
data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.1),
])

# 2. Pre-trained MobileNetV2 ബേസ് മോഡൽ ലോഡ് ചെയ്യുന്നു
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(img_height, img_width, 3),
    include_top=False,  # പഴയ അവസാന ലെയർ ഒഴിവാക്കുന്നു
    weights='imagenet'
)
base_model.trainable = False  # ബേസ് മോഡൽ മാറ്റാതെ ഫ്രീസ് ചെയ്യുന്നു

# 3. പുതിയ മോഡൽ ചേർത്ത് ഉണ്ടാക്കുന്നു
num_classes = len(class_names)

inputs = layers.Input(shape=(img_height, img_width, 3))
x = data_augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)  # MobileNetV2-ന് വേണ്ട പ്രീപ്രോസസിംഗ്
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation='softmax')(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

print("MobileNetV2 (Transfer Learning) ട്രെയിനിംഗ് തുടങ്ങുന്നു...")

# 4. ആദ്യ ഘട്ടം: നമ്മുടെ പുതിയ ലെയർ മാത്രം ട്രെയിൻ ചെയ്യുന്നു (10 epochs)
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)

# 5. മോഡൽ സേവ് ചെയ്യുന്നു (പഴയതിന് പകരം പുതിയ മികച്ച മോഡൽ)
model.save("agricycle_model.keras")
print("വിജയകരം! പുതിയ Transfer Learning മോഡൽ 'agricycle_model.keras' എന്ന പേരിൽ സേവ് ചെയ്തു.")