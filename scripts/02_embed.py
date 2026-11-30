
# scripts/02_embed.py

import os
import numpy as np
import pandas as pd
import torch

from sentence_transformers import SentenceTransformer


# 1. Налаштування

INPUT_FILE = "data/arxiv_subset.parquet"
OUTPUT_FILE = "embeddings/embeddings.npy"
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64


# 2. Завантаження датасету

print("Завантаження датасету...")

df = pd.read_parquet(INPUT_FILE)

print(f"Завантажено статей: {len(df)}")


# 3. Підготовка текстів

texts = (
    df["title"].astype(str)
    + " [SEP] "
    + df["abstract"].astype(str)
).tolist()

print(f"Підготовлено текстів: {len(texts)}")


# 4. Вибір обчислювального пристрою

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

print(f"Обчислювальний пристрій: {device}")


# 5. Завантаження моделі

print(f"Завантаження моделі: {MODEL_NAME}")

model = SentenceTransformer(
    MODEL_NAME,
    device=device
)


# 6. Генерація ембеддингів

print("Генерація ембеддингів...")

embeddings = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True
)


# 7. Перевірка результатів

print("\nРезультати:")

print(f"Кількість оброблених текстів: {len(embeddings)}")
print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
print(f"Форма матриці: {embeddings.shape}")

first_norm = np.linalg.norm(embeddings[0])

print(f"Норма першого ембеддингу: {first_norm:.6f}")


# 8. Перевірка коректності

assert embeddings.shape == (len(texts), 768)

assert np.isfinite(embeddings).all()

assert np.allclose(
    np.linalg.norm(embeddings, axis=1),
    1.0,
    atol=1e-5
)

print("Перевірка ембеддингів успішна!")


# 9. Створення директорії

os.makedirs("embeddings", exist_ok=True)


# 10. Збереження ембеддингів

np.save(OUTPUT_FILE, embeddings)

print(f"\nЕмбеддинги збережено в: {OUTPUT_FILE}")

file_size = os.path.getsize(OUTPUT_FILE) / (1024 ** 2)

print(f"Розмір файлу: {file_size:.2f} MB")
