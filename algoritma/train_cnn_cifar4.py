import numpy as np
import tensorflow as tf
from tensorflow import keras

CLASS_MAP = {3: 0, 5: 1, 4: 2, 7: 3}
TARGET_LABELS = list(CLASS_MAP.keys())

(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

def filter_classes(x, y, target):
    mask = np.isin(y.flatten(), target)
    return x[mask], np.array([CLASS_MAP[int(lbl)] for lbl in y[mask]])

x_train, y_train = filter_classes(x_train, y_train, TARGET_LABELS)
x_test, y_test = filter_classes(x_test, y_test, TARGET_LABELS)

x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

model = keras.Sequential([
    keras.layers.Input(shape=(32, 32, 3)),
    keras.layers.Conv2D(8, (3, 3), activation='relu', padding='valid'),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Conv2D(8, (3, 3), activation='relu', padding='valid'),
    keras.layers.GlobalAveragePooling2D(),
    keras.layers.Dense(4, activation='linear')
])

model.compile(optimizer='adam', loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=['accuracy'])
model.fit(x_train, y_train, epochs=10, batch_size=64, validation_data=(x_test, y_test))
print("Training complete. Next: run quantize_and_export.py")
