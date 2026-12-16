"""
quantize_and_export.py
Melatih model CNN sederhana pada CIFAR-4 (Cat, Dog, Deer, Horse),
melakukan kuantisasi INT8, dan mengekspor bobot ke format .mem untuk Verilog.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import os

# 1. Load & Filter CIFAR-10 ke 4 Kelas (Cat=3, Dog=5, Deer=4, Horse=7)
print("[1/4] Memuat dan memfilter dataset CIFAR-10...")
CLASS_MAP = {3: 0, 5: 1, 4: 2, 7: 3} # Map ke 0,1,2,3
TARGET_LABELS = list(CLASS_MAP.keys())

(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

# FIX: Flatten label dulu agar jadi 1D array sebelum di-mask
def filter_classes(x, y, target):
    y_flat = y.flatten()  # <-- INI PERBAIKANNYA
    mask = np.isin(y_flat, target)
    x_f = x[mask]
    y_f = np.array([CLASS_MAP[int(lbl)] for lbl in y_flat[mask]])
    return x_f, y_f

x_train, y_train = filter_classes(x_train, y_train, TARGET_LABELS)
x_test, y_test = filter_classes(x_test, y_test, TARGET_LABELS)

print(f"    Training set: {len(x_train)} images")
print(f"    Test set: {len(x_test)} images")

# Normalisasi ke 0-1
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# 2. Bangun Model (Harus persis sama dengan arsitektur di Verilog)
print("[2/4] Membangun dan melatih model CNN...")
model = keras.Sequential([
    keras.layers.Input(shape=(32, 32, 3)),
    keras.layers.Conv2D(8, (3, 3), activation='relu', padding='valid', name='conv1'),
    keras.layers.MaxPooling2D((2, 2), name='pool1'),
    keras.layers.Conv2D(8, (3, 3), activation='relu', padding='valid', name='conv2'),
    keras.layers.GlobalAveragePooling2D(name='gap'),
    keras.layers.Dense(4, activation='linear', name='dense')
])

model.compile(optimizer='adam',
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

# Latih 10 epoch (cukup untuk simulasi)
model.fit(x_train, y_train, epochs=10, batch_size=64, 
          validation_data=(x_test, y_test), verbose=1)

# 3. Kuantisasi Bobot ke INT8
print("[3/4] Melakukan kuantisasi INT8...")
def quantize_weights(weights, bits=8):
    qmax = (1 << (bits - 1)) - 1  # 127
    qmin = -(1 << (bits - 1))     # -128
    
    max_val = np.max(np.abs(weights))
    if max_val == 0: max_val = 1.0
    
    scale = qmax / max_val
    q_weights = np.round(weights * scale).astype(np.int32)
    q_weights = np.clip(q_weights, qmin, qmax)
    return q_weights, scale

# 4. Ekspor ke file .mem (Format Hexadecimal untuk $readmemh)
print("[4/4] Mengekspor bobot ke file .mem...")

os.makedirs('../verilog/rtl', exist_ok=True)

def save_to_mem(weights, filename):
    with open(filename, 'w') as f:
        for w in weights.flatten():
            # Konversi INT8 ke hex 2 digit (misal -1 jadi ff)
            f.write(f"{w & 0xFF:02x}\n")

# Ambil bobot dari model
c1_w, c1_b = model.get_layer('conv1').get_weights()
c2_w, c2_b = model.get_layer('conv2').get_weights()
fc_w, fc_b = model.get_layer('dense').get_weights()

# Kuantisasi
c1_w_q, _ = quantize_weights(c1_w)
c2_w_q, _ = quantize_weights(c2_w)
fc_w_q, _ = quantize_weights(fc_w)

# Simpan
save_to_mem(c1_w_q, '../verilog/rtl/c1_weights.mem')
save_to_mem(c2_w_q, '../verilog/rtl/c2_weights.mem')
save_to_mem(fc_w_q, '../verilog/rtl/fc_weights.mem')

print("\n✅ Selesai! File .mem berhasil dibuat di folder verilog/rtl/")
print("   - c1_weights.mem")
print("   - c2_weights.mem")
print("   - fc_weights.mem")
print("\nSilakan jalankan simulasi di Vivado/ModelSim.")