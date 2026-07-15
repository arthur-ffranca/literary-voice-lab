#!/usr/bin/env python3
"""Treina a mesma LSTM sobre os segmentos independentes de um autor."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument(
    "--author",
    required=True,
    choices=("dostoyevsky", "tolstoy", "conrad", "chekhov"),
)
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--smoke-test", action="store_true")
parser.add_argument("--force-cpu", action="store_true")
args = parser.parse_args()

if args.force_cpu:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Dense, Dropout, Embedding, LSTM
from tensorflow.keras.models import Sequential


ROOT = Path(__file__).resolve().parent
DATASET_MANIFEST = ROOT / "dataset_manifest.csv"
VOCABULARY_PATH = ROOT / "global_vocabulary.json"
ARTIFACTS_DIR = ROOT / "artifacts"
RESULTS_DIR = ROOT / "author_results"

SEQUENCE_LENGTH = 50
BATCH_SIZE = 128
EMBEDDING_DIM = 96
RNN_UNITS = 256
SHUFFLE_BUFFER = 20_000
RANDOM_SEED = 42


def load_rows(author: str) -> dict[str, list[dict[str, str]]]:
    with DATASET_MANIFEST.open(encoding="utf-8", newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["author_slug"] == author
        ]
    splits = {
        split: [row for row in rows if row["split"] == split]
        for split in ("train", "validation", "test")
    }
    if args.smoke_test:
        splits["train"] = splits["train"][:2]
        splits["validation"] = splits["validation"][:1]
        splits["test"] = splits["test"][:1]
    return splits


def load_vocabulary() -> tuple[list[str], dict[str, int]]:
    payload = json.loads(VOCABULARY_PATH.read_text(encoding="utf-8"))
    characters = payload["characters"]
    return characters, payload["character_to_index"]


def encode_segment(path: Path, char_to_index: dict[str, int]) -> np.ndarray:
    text = path.read_text(encoding="utf-8")
    try:
        return np.fromiter(
            (char_to_index[character] for character in text),
            dtype=np.int32,
            count=len(text),
        )
    except KeyError as error:
        raise RuntimeError(f"Caractere fora do vocabulário em {path}: {error}")


def build_dataset(
    rows: list[dict[str, str]],
    char_to_index: dict[str, int],
    training: bool,
) -> tuple[tf.data.Dataset, int, int]:
    input_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    sequence_count = 0
    character_count = 0

    for row in rows:
        path = ROOT / row["path"]
        encoded = encode_segment(path, char_to_index)
        character_count += len(encoded)
        windows = np.lib.stride_tricks.sliding_window_view(
            encoded,
            SEQUENCE_LENGTH + 1,
        )
        input_parts.append(windows[:, :-1])
        target_parts.append(windows[:, -1])
        sequence_count += len(windows)

    if not input_parts:
        raise RuntimeError("Split vazio")

    inputs = np.concatenate(input_parts, axis=0)
    targets = np.concatenate(target_parts, axis=0)
    combined = tf.data.Dataset.from_tensor_slices((inputs, targets))
    if training:
        combined = combined.shuffle(
            SHUFFLE_BUFFER,
            seed=RANDOM_SEED,
            reshuffle_each_iteration=True,
        )
    combined = combined.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return combined, sequence_count, character_count


def build_model(vocabulary_size: int) -> Sequential:
    model = Sequential(
        [
            Embedding(vocabulary_size, EMBEDDING_DIM),
            LSTM(RNN_UNITS, return_sequences=True),
            Dropout(0.2),
            LSTM(RNN_UNITS),
            Dropout(0.2),
            Dense(vocabulary_size, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def generate_text(
    model: Sequential,
    seed: str,
    characters: list[str],
    char_to_index: dict[str, int],
    length: int = 300,
    temperature: float = 0.7,
) -> str:
    generated = seed
    context = seed
    for _ in range(length):
        padded = context[-SEQUENCE_LENGTH:].rjust(SEQUENCE_LENGTH)
        encoded = np.array(
            [[char_to_index[character] for character in padded]],
            dtype=np.int32,
        )
        probabilities = model(encoded, training=False).numpy()[0].astype(np.float64)
        probabilities = np.log(np.maximum(probabilities, 1e-12)) / temperature
        probabilities = np.exp(probabilities - probabilities.max())
        probabilities /= probabilities.sum()
        next_index = np.random.choice(len(characters), p=probabilities)
        next_character = characters[next_index]
        generated += next_character
        context += next_character
    return generated


def main() -> None:
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    characters, char_to_index = load_vocabulary()
    splits = load_rows(args.author)

    train_data, train_sequences, train_characters = build_dataset(
        splits["train"], char_to_index, training=True
    )
    validation_data, validation_sequences, validation_characters = build_dataset(
        splits["validation"], char_to_index, training=False
    )
    test_data, test_sequences, test_characters = build_dataset(
        splits["test"], char_to_index, training=False
    )

    run_name = f"{args.author}_smoke" if args.smoke_test else args.author
    artifact_dir = ARTIFACTS_DIR / run_name
    artifact_dir.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model = build_model(len(characters))
    gpus = tf.config.list_physical_devices("GPU")

    print(f"Autor: {args.author}")
    print(f"GPU: {gpus}")
    print(f"Vocabulário: {len(characters)}")
    print(
        f"Treino: {len(splits['train'])} blocos, "
        f"{train_characters:,} chars, {train_sequences:,} sequências"
    )
    print(
        f"Validação: {len(splits['validation'])} blocos, "
        f"{validation_characters:,} chars, {validation_sequences:,} sequências"
    )
    print(
        f"Teste: {len(splits['test'])} blocos, "
        f"{test_characters:,} chars, {test_sequences:,} sequências"
    )

    start = time.perf_counter()
    history = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=args.epochs,
        callbacks=[
            EarlyStopping(
                monitor="val_loss",
                patience=1,
                restore_best_weights=True,
            ),
            ModelCheckpoint(
                artifact_dir / "best_model.keras",
                monitor="val_loss",
                save_best_only=True,
            ),
            CSVLogger(artifact_dir / "training.csv"),
        ],
        shuffle=False,
        verbose=2,
    )
    elapsed = time.perf_counter() - start
    test_loss, test_accuracy = model.evaluate(test_data, verbose=0)

    seeds = {
        "dostoyevsky": "He looked at the door and thought",
        "tolstoy": "She entered the room and saw",
        "conrad": "The darkness beyond the river",
        "chekhov": "It was a quiet evening when",
    }
    generated = generate_text(
        model,
        seeds[args.author],
        characters,
        char_to_index,
    )

    model.save(artifact_dir / "final_model.keras")
    result = {
        "author": args.author,
        "smoke_test": args.smoke_test,
        "epochs_requested": args.epochs,
        "epochs_completed": len(history.history["loss"]),
        "gpu_visible": bool(gpus),
        "vocabulary_size": len(characters),
        "sequence_length": SEQUENCE_LENGTH,
        "batch_size": BATCH_SIZE,
        "blocks": {split: len(rows) for split, rows in splits.items()},
        "characters": {
            "train": train_characters,
            "validation": validation_characters,
            "test": test_characters,
        },
        "sequences": {
            "train": train_sequences,
            "validation": validation_sequences,
            "test": test_sequences,
        },
        "duration_seconds": round(elapsed, 3),
        "history": {
            key: [round(float(value), 6) for value in values]
            for key, values in history.history.items()
        },
        "test_loss": round(float(test_loss), 6),
        "test_accuracy": round(float(test_accuracy), 6),
        "seed": seeds[args.author],
        "generated_text": generated,
    }
    result_path = RESULTS_DIR / f"{run_name}.json"
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print(f"Tempo: {elapsed:.2f}s")
    print(f"Teste — loss: {test_loss:.4f}, accuracy: {test_accuracy:.4f}")
    print("\nTexto gerado:\n")
    print(generated)
    print(f"\nResultado: {result_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
