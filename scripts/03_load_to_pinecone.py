
# scripts/03_load_to_pinecone.py

import os
import time
import numpy as np
import pandas as pd

from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec


# Завантаження змінних середовища
load_dotenv()

# Конфігурація
INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"

INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200

# Ініціалізація клієнта Pinecone
print("Підключення до Pinecone...")

pc = Pinecone(
    api_key=os.environ["PINECONE_API_KEY"]
)

# Створення індексу, якщо він ще не існує
if INDEX_NAME not in pc.list_indexes().names():

    print(f"Створення індексу {INDEX_NAME}...")

    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

else:
    print(f"Індекс {INDEX_NAME} вже існує.")

# Очікування готовності індексу
while not pc.describe_index(INDEX_NAME).status["ready"]:
    print("Очікування готовності індексу...")
    time.sleep(5)

# Перевірка конфігурації індексу
index_info = pc.describe_index(INDEX_NAME)

assert index_info.dimension == VECTOR_DIM, \
    "Неправильна розмірність індексу!"

assert index_info.metric == "cosine", \
    "Неправильна метрика індексу!"

# Підключення до індексу
index = pc.Index(INDEX_NAME)

print("Індекс готовий до роботи.")

# Завантаження датасету
print("\nЗавантаження датасету...")

df = pd.read_parquet(INPUT_PARQUET)

# Завантаження ембеддингів
print("Завантаження ембеддингів...")

embeddings = np.load(INPUT_EMBEDDINGS)

# Перевірка даних
print(f"Кількість статей: {len(df)}")
print(f"Форма матриці: {embeddings.shape}")

assert len(df) == len(embeddings), \
    "Кількість статей та ембеддингів не збігається!"

assert embeddings.shape == (len(df), VECTOR_DIM), \
    "Неправильна форма матриці!"

assert np.isfinite(embeddings).all(), \
    "Ембеддинги містять некоректні значення!"

# Перевірка наявності необхідних колонок
required_columns = [
    "id", "title", "abstract",
    "authors", "year", "category"
]

assert all(col in df.columns for col in required_columns), \
    "У датасеті відсутні необхідні колонки!"

# Підготовка та завантаження батчів
print("\nЗавантаження векторів у Pinecone...")

for start in tqdm(
    range(0, len(df), BATCH_SIZE),
    desc="Uploading batches",
    unit="batch"
):

    end = min(start + BATCH_SIZE, len(df))

    vectors = []

    for i in range(start, end):

        row = df.iloc[i]

        # Перетворення списку авторів на рядок
        authors = row["authors"]

        if isinstance(authors, (list, tuple, np.ndarray)):
            authors = ", ".join(map(str, authors))
        else:
            authors = str(authors)

        # Формування об'єкта вектора
        vector = {
            "id": f"paper_{i}",

            "values": embeddings[i].tolist(),

            "metadata": {
                "arxiv_id": str(row["id"]),
                "title": str(row["title"]),
                "abstract": str(row["abstract"])[:500],
                "authors": authors[:200],
                "year": int(row["year"]),
                "category": str(row["category"])
            }
        }

        vectors.append(vector)

    # Завантаження батчу
    index.upsert(vectors=vectors)

print("\nЗавантаження завершено!")

# Очікування оновлення статистики індексу
print("Перевірка статистики індексу...")

for attempt in range(30):

    stats = index.describe_index_stats()

    total_vectors = stats["total_vector_count"]

    if total_vectors >= len(df):
        break

    time.sleep(5)

# Виведення результатів
print("\nРезультати:")
print(f"Назва індексу: {INDEX_NAME}")
print(f"Розмірність: {VECTOR_DIM}")
print(f"Кількість векторів в індексі: {total_vectors}")
print(f"Очікувана кількість векторів: {len(df)}")

if total_vectors == len(df):
    print("Перевірка успішна!")
else:
    print("Увага: перевірте кількість векторів.")

print("\nПовна статистика індексу:")
print(stats)
