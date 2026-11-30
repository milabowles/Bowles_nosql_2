# scripts/04_search.py

import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer


# ==================================================
# 1. КОНФІГУРАЦІЯ
# ==================================================

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"

TOP_K = 5
VECTOR_DIM = 768

CURRENT_YEAR = datetime.now().year
MIN_YEAR = CURRENT_YEAR - 5


# ==================================================
# 2. ПІДКЛЮЧЕННЯ ДО PINECONE
# ==================================================

print("Підключення до Pinecone...")

pc = Pinecone(
    api_key=os.environ["PINECONE_API_KEY"]
)

index = pc.Index(INDEX_NAME)

stats = index.describe_index_stats()

print("Підключення успішне!")
print(f"Кількість векторів: {stats['total_vector_count']}")

if stats["total_vector_count"] == 0:
    raise RuntimeError("Індекс Pinecone порожній!")


# ==================================================
# 3. ЗАВАНТАЖЕННЯ МОДЕЛІ
# ==================================================

print("\nЗавантаження моделі SPECTER2...")

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

print(f"Пристрій: {device}")

model = SentenceTransformer(
    MODEL_NAME,
    device=device
)

print("Модель завантажено!")


# ==================================================
# 4. ЗАВАНТАЖЕННЯ ЛОКАЛЬНИХ ДАНИХ
# ==================================================

df = pd.read_parquet(INPUT_PARQUET)

embeddings = np.load(INPUT_EMBEDDINGS)

assert embeddings.shape == (len(df), VECTOR_DIM)

assert np.isfinite(embeddings).all()

norms = np.linalg.norm(embeddings, axis=1)

print(f"\nКількість статей: {len(df)}")
print(f"Форма матриці: {embeddings.shape}")
print(f"Середня норма: {norms.mean():.6f}")

print(
    "Вектори нормалізовані:",
    np.allclose(norms, 1.0, atol=1e-5)
)

# Таблиця для пошуку повної анотації за arxiv_id

papers_by_id = df.set_index(
    df["id"].astype(str)
)


# ==================================================
# 5. КОДУВАННЯ ПОШУКОВОГО ЗАПИТУ
# ==================================================

def encode_query(query):

    query_embedding = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    assert query_embedding.shape == (VECTOR_DIM,)

    assert np.isfinite(query_embedding).all()

    return query_embedding


# ==================================================
# 6. СЕМАНТИЧНИЙ ПОШУК У PINECONE
# ==================================================

def semantic_search(
    query,
    metadata_filter=None,
    top_k=TOP_K
):

    query_vector = encode_query(query)

    params = {
        "vector": query_vector.tolist(),
        "top_k": top_k,
        "include_metadata": True,
        "include_values": False
    }

    if metadata_filter is not None:
        params["filter"] = metadata_filter

    results = index.query(**params)

    return results


# ==================================================
# 7. ВИВЕДЕННЯ РЕЗУЛЬТАТІВ PINECONE
# ==================================================

def print_results(results):

    matches = results["matches"]

    if not matches:
        print("Статей не знайдено.")
        return

    for rank, match in enumerate(matches, start=1):

        metadata = match["metadata"]

        arxiv_id = str(
            metadata.get("arxiv_id", "")
        )

        abstract = metadata.get("abstract", "")

        # Отримуємо повну анотацію з Parquet

        if arxiv_id in papers_by_id.index:

            abstract = str(
                papers_by_id.loc[arxiv_id, "abstract"]
            )

        print(f"\nРезультат #{rank}")
        print(f"ID: {match['id']}")
        print(f"Score: {match['score']:.6f}")
        print(f"Title: {metadata.get('title', '')}")
        print(f"Category: {metadata.get('category', '')}")
        print(f"Year: {metadata.get('year', '')}")
        print(f"Abstract: {abstract[:300]}...")
        print("-" * 70)


# ==================================================
# 8. ЧИСТИЙ СЕМАНТИЧНИЙ ПОШУК
# ==================================================

print("\n" + "=" * 70)
print("ЧИСТИЙ СЕМАНТИЧНИЙ ПОШУК")
print("=" * 70)

query = "teaching machines to recognize objects in pictures"

print(f"Запит: {query}")

semantic_results = semantic_search(query)

print_results(semantic_results)


# ==================================================
# 9. ПОШУК З ФІЛЬТРАЦІЄЮ
# ==================================================

filter_query = "reinforcement learning"

# Приклад A: нові статті категорії cs.LG

print("\n" + "=" * 70)
print("ПРИКЛАД A: НОВІ СТАТТІ")
print("=" * 70)

print(f"Запит: {filter_query}")
print(f"Рік: від {MIN_YEAR} до {CURRENT_YEAR}")
print("Категорія: cs.LG")

filter_a = {
    "$and": [
        {
            "year": {
                "$gte": MIN_YEAR,
                "$lte": CURRENT_YEAR
            }
        },
        {
            "category": {
                "$eq": "cs.LG"
            }
        }
    ]
}

results_a = semantic_search(
    filter_query,
    metadata_filter=filter_a
)

print_results(results_a)


# Приклад B: статті до 2015 року

print("\n" + "=" * 70)
print("ПРИКЛАД B: СТАТТІ ДО 2015 РОКУ")
print("=" * 70)

print(f"Запит: {filter_query}")
print("Категорія: будь-яка")

filter_b = {
    "year": {
        "$lt": 2015
    }
}

results_b = semantic_search(
    filter_query,
    metadata_filter=filter_b
)

print_results(results_b)


# ==================================================
# 10. ПОРІВНЯННЯ ФІЛЬТРОВАНИХ РЕЗУЛЬТАТІВ
# ==================================================

print("\n" + "=" * 70)
print("ПОРІВНЯННЯ ФІЛЬТРІВ")
print("=" * 70)

matches_a = results_a["matches"]
matches_b = results_b["matches"]

ids_a = {match["id"] for match in matches_a}
ids_b = {match["id"] for match in matches_b}

print(f"Результатів A: {len(matches_a)}")
print(f"Результатів B: {len(matches_b)}")
print(f"Спільних статей: {len(ids_a & ids_b)}")

if matches_a:

    print(
        "Середній score A:",
        round(
            np.mean([m["score"] for m in matches_a]),
            6
        )
    )

if matches_b:

    print(
        "Середній score B:",
        round(
            np.mean([m["score"] for m in matches_b]),
            6
        )
    )

print(
    "\nФільтр A обмежує пошук новими "
    "статтями категорії cs.LG."
)

print(
    "Фільтр B дозволяє знаходити старі "
    "статті будь-якої категорії."
)

if not matches_a:

    print(
        "Увага: у підмножині датасету "
        "можуть бути відсутні статті, "
        "що відповідають фільтру A."
    )


# ==================================================
# 11. ЛОКАЛЬНЕ ОБЧИСЛЕННЯ МЕТРИК
# ==================================================

print("\n" + "=" * 70)
print("ЛОКАЛЬНЕ ПОРІВНЯННЯ МЕТРИК")
print("=" * 70)

print(f"Запит: {query}")

query_vector = encode_query(query)

# Для точніших математичних обчислень

local_embeddings = embeddings.astype(np.float64)
query_vector = query_vector.astype(np.float64)


# COSINE SIMILARITY

cosine_scores = (
    local_embeddings @ query_vector
) / (
    np.linalg.norm(local_embeddings, axis=1)
    * np.linalg.norm(query_vector)
)


# DOT PRODUCT

dot_scores = local_embeddings @ query_vector


# L2-DISTANCE

l2_distances = np.linalg.norm(
    local_embeddings - query_vector,
    axis=1
)


# TOP-5 для кожної метрики

cosine_top = np.argsort(
    -cosine_scores
)[:TOP_K]

dot_top = np.argsort(
    -dot_scores
)[:TOP_K]

l2_top = np.argsort(
    l2_distances
)[:TOP_K]


# ==================================================
# 12. ВИВЕДЕННЯ ЛОКАЛЬНИХ РЕЗУЛЬТАТІВ
# ==================================================

def print_local_results(
    metric_name,
    top_indices,
    scores
):

    print("\n" + "=" * 70)
    print(metric_name)
    print("=" * 70)

    for rank, i in enumerate(top_indices, start=1):

        row = df.iloc[i]

        print(f"\nРезультат #{rank}")
        print(f"ID: paper_{i}")
        print(f"Score: {scores[i]:.6f}")
        print(f"Title: {row['title']}")
        print(f"Category: {row['category']}")
        print(f"Year: {row['year']}")
        print(f"Abstract: {str(row['abstract'])[:300]}...")
        print("-" * 70)


print_local_results(
    "COSINE SIMILARITY",
    cosine_top,
    cosine_scores
)

print_local_results(
    "DOT PRODUCT",
    dot_top,
    dot_scores
)

print_local_results(
    "L2-DISTANCE",
    l2_top,
    l2_distances
)


# ==================================================
# 13. ПОРІВНЯННЯ ТОП-5
# ==================================================

print("\n" + "=" * 70)
print("ПОРІВНЯННЯ ТОП-5")
print("=" * 70)

comparison = pd.DataFrame({
    "Rank": range(1, TOP_K + 1),
    "Cosine ID": [
        f"paper_{i}" for i in cosine_top
    ],
    "Dot ID": [
        f"paper_{i}" for i in dot_top
    ],
    "L2 ID": [
        f"paper_{i}" for i in l2_top
    ],
    "Cosine": cosine_scores[cosine_top],
    "Dot": dot_scores[dot_top],
    "L2": l2_distances[l2_top]
})

print(comparison.to_string(index=False))

print(
    "\nCosine і Dot: однаковий порядок:",
    np.array_equal(cosine_top, dot_top)
)

print(
    "Cosine і L2: однаковий порядок:",
    np.array_equal(cosine_top, l2_top)
)

print(
    "Спільних статей Cosine і Dot:",
    len(set(cosine_top) & set(dot_top))
)

print(
    "Спільних статей Cosine і L2:",
    len(set(cosine_top) & set(l2_top))
)

print(
    "Максимальна різниця Cosine і Dot:",
    np.max(np.abs(cosine_scores - dot_scores))
)


# ==================================================
# 14. ПОРІВНЯННЯ PINECONE І NUMPY
# ==================================================

print("\n" + "=" * 70)
print("PINECONE VS LOCAL COSINE")
print("=" * 70)

pinecone_ids = [
    match["id"]
    for match in semantic_results["matches"]
]

local_ids = [
    f"paper_{i}" for i in cosine_top
]

common_ids = set(pinecone_ids) & set(local_ids)

print(f"Pinecone Top-5: {pinecone_ids}")
print(f"Local Top-5: {local_ids}")

print(
    f"Спільних статей: "
    f"{len(common_ids)}/{TOP_K}"
)

print(
    "Однаковий порядок:",
    pinecone_ids == local_ids
)

print("\nПошук та порівняння завершено!")