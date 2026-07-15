#!/usr/bin/env python3
"""Benchmark controlado da mesma LSTM em CPU e GPU."""

import argparse
import json
import os
import time

parser = argparse.ArgumentParser()
parser.add_argument("--device", choices=("cpu", "gpu"), required=True)
args = parser.parse_args()

if args.device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dense, Dropout, Embedding, LSTM
from tensorflow.keras.models import Sequential

tf.keras.utils.set_random_seed(42)

SEQUENCES = 10_000
SEQUENCE_LENGTH = 50
VOCAB_SIZE = 78
EMBEDDING_DIM = 96
RNN_UNITS = 256
BATCH_SIZE = 32

rng = np.random.default_rng(42)
x_train = rng.integers(
    0,
    VOCAB_SIZE,
    size=(SEQUENCES, SEQUENCE_LENGTH),
    dtype=np.int32,
)
y_train = rng.integers(0, VOCAB_SIZE, size=SEQUENCES, dtype=np.int32)

model = Sequential([
    Embedding(VOCAB_SIZE, EMBEDDING_DIM),
    LSTM(RNN_UNITS, return_sequences=True),
    Dropout(0.2),
    LSTM(RNN_UNITS),
    Dropout(0.2),
    Dense(VOCAB_SIZE, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")

devices = tf.config.list_physical_devices("GPU")
start = time.perf_counter()
history = model.fit(
    x_train,
    y_train,
    epochs=1,
    batch_size=BATCH_SIZE,
    verbose=2,
)
elapsed = time.perf_counter() - start
steps = int(np.ceil(SEQUENCES / BATCH_SIZE))

result = {
    "requested_device": args.device,
    "gpu_visible": bool(devices),
    "sequences": SEQUENCES,
    "steps": steps,
    "seconds": round(elapsed, 3),
    "ms_per_step": round(elapsed * 1000 / steps, 3),
    "loss": round(float(history.history["loss"][-1]), 4),
}
print("BENCHMARK_RESULT=" + json.dumps(result, sort_keys=True))
