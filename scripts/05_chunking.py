# scripts/05_chunking.py

import os
import re
import time
import hashlib

import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer


# ==================================================
# 1. CONFIGURATION
# ==================================================

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768

INPUT_PARQUET = "data/arxiv_subset.parquet"

FIXED_INDEX = "arxiv-chunks-fixed"
SEMANTIC_INDEX = "arxiv-chunks-semantic"

NUM_ARTICLES = 30

CHUNK_SIZE = 100
OVERLAP = 20

BATCH_SIZE = 100
TOP_K = 5

CLOUD = "aws"
REGION = "us-east-1"


# ==================================================
# 2. CONNECT TO PINECONE
# ==================================================

print("Підключення до Pinecone...")

pc = Pinecone(
    api_key=os.environ["PINECONE_API_KEY"]
)

print("Підключення успішне!")


# ==================================================
# 3. LOAD EMBEDDING MODEL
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

tokenizer = model.tokenizer

MAX_TOKENS = min(
    512,
    int(model.max_seq_length)
)

print("Модель завантажено!")
print(f"Максимальна кількість токенів: {MAX_TOKENS}")


# ==================================================
# 4. LOAD DATASET
# ==================================================

print("\nЗавантаження датасету...")

df = pd.read_parquet(INPUT_PARQUET)

print(f"Загальна кількість статей: {len(df)}")

df = df.dropna(
    subset=["abstract"]
).copy()

df["abstract"] = df["abstract"].astype(str)

df["abstract_words"] = df["abstract"].apply(
    lambda text: len(text.split())
)

df["abstract_tokens"] = df["abstract"].apply(
    lambda text: len(
        tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=False,
            verbose=False
        )
    )
)

# Select 30 longest abstracts by word count

longest_articles = df.nlargest(
    NUM_ARTICLES,
    "abstract_words"
).reset_index(drop=True)

print("\n30 найдовших анотацій:")

print(
    longest_articles[
        [
            "id",
            "title",
            "abstract_words",
            "abstract_tokens"
        ]
    ].to_string(index=False)
)

print(
    "\nСередня кількість слів:",
    round(
        longest_articles["abstract_words"].mean(),
        2
    )
)

print(
    "Максимальна кількість слів:",
    longest_articles["abstract_words"].max()
)

print(
    "Максимальна кількість токенів:",
    longest_articles["abstract_tokens"].max()
)

print(
    "Анотацій понад ліміт моделі:",
    (
        longest_articles["abstract_tokens"]
        > MAX_TOKENS
    ).sum()
)


# ==================================================
# 5. FIXED-SIZE CHUNKING
# ==================================================

def fixed_size_chunking(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=OVERLAP
):

    if not 0 <= overlap < chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size"
        )

    words = text.split()

    if not words:
        return []

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        end = min(
            start + chunk_size,
            len(words)
        )

        chunk = " ".join(
            words[start:end]
        )

        chunks.append(chunk)

        if end == len(words):
            break

    return chunks


# ==================================================
# 6. SEMANTIC CHUNKING
# ==================================================

def semantic_chunking(
    text,
    max_words=CHUNK_SIZE
):

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    if not text:
        return []

    # Split text into sentences

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text
    )

    chunks = []

    current_sentences = []
    current_words = 0

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        words = sentence.split()

        sentence_length = len(words)

        # Handle exceptionally long sentences

        if sentence_length > max_words:

            if current_sentences:

                chunks.append(
                    " ".join(current_sentences)
                )

                current_sentences = []
                current_words = 0

            long_sentence_chunks = (
                fixed_size_chunking(
                    sentence,
                    chunk_size=max_words,
                    overlap=0
                )
            )

            chunks.extend(
                long_sentence_chunks
            )

            continue

        # Add sentence if it fits

        if current_words + sentence_length <= max_words:

            current_sentences.append(
                sentence
            )

            current_words += sentence_length

        else:

            if current_sentences:

                chunks.append(
                    " ".join(current_sentences)
                )

            current_sentences = [sentence]

            current_words = sentence_length

    if current_sentences:

        chunks.append(
            " ".join(current_sentences)
        )

    return chunks


# ==================================================
# 7. TOKEN LIMIT VALIDATION
# ==================================================

def count_tokens(text):

    return len(
        tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=False,
            verbose=False
        )
    )


def enforce_token_limit(text):

    if count_tokens(text) <= MAX_TOKENS:
        return [text]

    words = text.split()

    if len(words) <= 1:

        token_ids = tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False,
            verbose=False
        )

        budget = (
            MAX_TOKENS
            - tokenizer.num_special_tokens_to_add()
        )

        return [
            tokenizer.decode(
                token_ids[i:i + budget]
            )
            for i in range(
                0,
                len(token_ids),
                budget
            )
        ]

    midpoint = len(words) // 2

    left = " ".join(words[:midpoint])

    right = " ".join(words[midpoint:])

    return (
        enforce_token_limit(left)
        + enforce_token_limit(right)
    )


# ==================================================
# 8. PREPARE CHUNKS
# ==================================================

def prepare_chunks(articles, strategy):

    records = []

    for _, row in articles.iterrows():

        abstract = str(row["abstract"])

        if strategy == "fixed":

            chunks = fixed_size_chunking(
                abstract
            )

        elif strategy == "semantic":

            chunks = semantic_chunking(
                abstract
            )

        else:

            raise ValueError(
                "Unknown chunking strategy"
            )

        safe_chunks = []

        for chunk in chunks:

            safe_chunks.extend(
                enforce_token_limit(chunk)
            )

        for chunk_number, chunk in enumerate(
            safe_chunks
        ):

            arxiv_id = str(row["id"])

            safe_id = hashlib.sha256(
                arxiv_id.encode("utf-8")
            ).hexdigest()[:24]

            record = {
                "id": (
                    f"{strategy}_{safe_id}"
                    f"_chunk_{chunk_number}"
                ),
                "text": chunk,
                "metadata": {
                    "arxiv_id": arxiv_id,
                    "title": str(row["title"]),
                    "chunk_text": chunk,
                    "chunk_number": chunk_number,
                    "year": int(row["year"]),
                    "category": str(row["category"]),
                    "strategy": strategy,
                    "word_count": len(chunk.split()),
                    "token_count": count_tokens(chunk)
                }
            }

            records.append(record)

    return records


print("\nСтворення fixed-size chunks...")

fixed_chunks = prepare_chunks(
    longest_articles,
    "fixed"
)

print("\nСтворення semantic chunks...")

semantic_chunks = prepare_chunks(
    longest_articles,
    "semantic"
)

print(
    f"\nFixed-size chunks: {len(fixed_chunks)}"
)

print(
    f"Semantic chunks: {len(semantic_chunks)}"
)


# ==================================================
# 9. CHUNKING STATISTICS
# ==================================================

def chunk_statistics(records, strategy):

    word_counts = [
        r["metadata"]["word_count"]
        for r in records
    ]

    token_counts = [
        r["metadata"]["token_count"]
        for r in records
    ]

    incomplete_endings = sum(
        not r["text"].rstrip().endswith(
            (".", "!", "?")
        )
        for r in records
    )

    return {
        "Strategy": strategy,
        "Chunks": len(records),
        "Mean words": round(
            np.mean(word_counts), 2
        ),
        "Min words": min(word_counts),
        "Max words": max(word_counts),
        "Total words": sum(word_counts),
        "Mean tokens": round(
            np.mean(token_counts), 2
        ),
        "Max tokens": max(token_counts),
        "Non-sentence endings": incomplete_endings,
        "Over token limit": sum(
            n > MAX_TOKENS
            for n in token_counts
        )
    }


statistics = pd.DataFrame([
    chunk_statistics(
        fixed_chunks,
        "Fixed-size"
    ),
    chunk_statistics(
        semantic_chunks,
        "Semantic"
    )
])

print("\n" + "=" * 70)
print("CHUNKING STATISTICS")
print("=" * 70)

print(
    statistics.to_string(index=False)
)

original_words = int(
    longest_articles["abstract_words"].sum()
)

fixed_total_words = sum(
    r["metadata"]["word_count"]
    for r in fixed_chunks
)

semantic_total_words = sum(
    r["metadata"]["word_count"]
    for r in semantic_chunks
)

print(
    f"\nOriginal words: {original_words}"
)

print(
    f"Fixed-size processed words: "
    f"{fixed_total_words}"
)

print(
    f"Semantic processed words: "
    f"{semantic_total_words}"
)

print(
    f"Fixed-size extra words: "
    f"{fixed_total_words - original_words}"
)


# ==================================================
# 10. COMPARE CHUNK EXAMPLES
# ==================================================

example_id = str(
    longest_articles.iloc[0]["id"]
)

print("\n" + "=" * 70)
print("CHUNK EXAMPLES")
print("=" * 70)

print(
    "Article:",
    longest_articles.iloc[0]["title"]
)

for strategy, records in [
    ("FIXED-SIZE", fixed_chunks),
    ("SEMANTIC", semantic_chunks)
]:

    print(f"\n{strategy}")

    examples = [
        r for r in records
        if r["metadata"]["arxiv_id"] == example_id
    ]

    for record in examples[:3]:

        print(
            f"\nChunk "
            f"{record['metadata']['chunk_number']}"
        )

        print(record["text"])


# ==================================================
# 11. OVERLAP EXPERIMENT
# ==================================================

print("\n" + "=" * 70)
print("OVERLAP EXPERIMENT")
print("=" * 70)

overlap_results = []

for overlap_value in [0, 10, 20, 30, 50]:

    experiment_chunks = []

    for text in longest_articles["abstract"]:

        experiment_chunks.extend(
            fixed_size_chunking(
                text,
                chunk_size=CHUNK_SIZE,
                overlap=overlap_value
            )
        )

    total_words = sum(
        len(chunk.split())
        for chunk in experiment_chunks
    )

    overlap_results.append({
        "Overlap": overlap_value,
        "Step": CHUNK_SIZE - overlap_value,
        "Chunks": len(experiment_chunks),
        "Processed words": total_words,
        "Repeated words": total_words - original_words
    })

overlap_df = pd.DataFrame(
    overlap_results
)

print(
    overlap_df.to_string(index=False)
)


# ==================================================
# 12. CREATE PINECONE INDEXES
# ==================================================

def create_index(index_name):

    existing_indexes = (
        pc.list_indexes().names()
    )

    if index_name not in existing_indexes:

        print(
            f"\nСтворення індексу: "
            f"{index_name}"
        )

        pc.create_index(
            name=index_name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=CLOUD,
                region=REGION
            )
        )

    else:

        print(
            f"\nІндекс {index_name} "
            f"вже існує."
        )

    for attempt in range(60):

        info = pc.describe_index(
            index_name
        )

        if info.status["ready"]:
            break

        print(
            "Очікування готовності індексу..."
        )

        time.sleep(5)

    else:

        raise TimeoutError(
            f"Index {index_name} is not ready"
        )

    assert info.dimension == VECTOR_DIM

    assert info.metric == "cosine"

    print(
        f"Індекс {index_name} готовий!"
    )

    return pc.Index(index_name)


fixed_index = create_index(
    FIXED_INDEX
)

semantic_index = create_index(
    SEMANTIC_INDEX
)


# ==================================================
# 13. GENERATE CHUNK EMBEDDINGS
# ==================================================

def generate_embeddings(records):

    texts = [
        record["text"]
        for record in records
    ]

    assert all(
        count_tokens(text) <= MAX_TOKENS
        for text in texts
    )

    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    assert embeddings.shape == (
        len(records),
        VECTOR_DIM
    )

    assert np.isfinite(
        embeddings
    ).all()

    assert np.allclose(
        np.linalg.norm(
            embeddings,
            axis=1
        ),
        1.0,
        atol=1e-5
    )

    return embeddings


print(
    "\nГенерація fixed-size embeddings..."
)

fixed_embeddings = generate_embeddings(
    fixed_chunks
)

print(
    "\nГенерація semantic embeddings..."
)

semantic_embeddings = generate_embeddings(
    semantic_chunks
)

print(
    f"\nFixed embeddings shape: "
    f"{fixed_embeddings.shape}"
)

print(
    f"Semantic embeddings shape: "
    f"{semantic_embeddings.shape}"
)


# ==================================================
# 14. UPLOAD CHUNKS TO PINECONE
# ==================================================

def upload_chunks(
    index,
    records,
    embeddings,
    index_name
):

    print(
        f"\nЗавантаження в {index_name}..."
    )

    for start in tqdm(
        range(
            0,
            len(records),
            BATCH_SIZE
        ),
        desc=index_name,
        unit="batch"
    ):

        end = min(
            start + BATCH_SIZE,
            len(records)
        )

        vectors = []

        for i in range(start, end):

            vectors.append({
                "id": records[i]["id"],
                "values": embeddings[i].tolist(),
                "metadata": records[i]["metadata"]
            })

        index.upsert(
            vectors=vectors
        )

    print(
        f"Завантажено чанків: "
        f"{len(records)}"
    )

    for attempt in range(30):

        stats = index.describe_index_stats()

        total = stats["total_vector_count"]

        if total >= len(records):
            break

        time.sleep(3)

    print(
        f"Векторів в індексі: {total}"
    )

    if total != len(records):

        print(
            "Увага: кількість векторів "
            "відрізняється від очікуваної. "
            "Можлива затримка індексації "
            "або наявність старих записів."
        )


upload_chunks(
    fixed_index,
    fixed_chunks,
    fixed_embeddings,
    FIXED_INDEX
)

upload_chunks(
    semantic_index,
    semantic_chunks,
    semantic_embeddings,
    SEMANTIC_INDEX
)


# ==================================================
# 15. SEARCH FUNCTION
# ==================================================

def search_chunks(
    index,
    query_vector,
    top_k=TOP_K
):

    return index.query(
        vector=query_vector.tolist(),
        top_k=top_k,
        include_metadata=True,
        include_values=False
    )


# ==================================================
# 16. PRINT SEARCH RESULTS
# ==================================================

def print_search_results(
    results,
    strategy
):

    print(f"\n{strategy}")
    print("-" * 70)

    matches = results["matches"]

    if not matches:

        print("Результатів не знайдено.")

        return

    for rank, match in enumerate(
        matches,
        start=1
    ):

        metadata = match["metadata"]

        print(f"\nRank: {rank}")

        print(
            f"Score: "
            f"{match['score']:.6f}"
        )

        print(
            f"Title: "
            f"{metadata.get('title', '')}"
        )

        print(
            f"ArXiv ID: "
            f"{metadata.get('arxiv_id', '')}"
        )

        print(
            f"Chunk number: "
            f"{metadata.get('chunk_number', '')}"
        )

        print(
            f"Year: "
            f"{metadata.get('year', '')}"
        )

        print(
            f"Category: "
            f"{metadata.get('category', '')}"
        )

        print(
            f"Chunk text: "
            f"{metadata.get('chunk_text', '')[:350]}"
        )

        print("-" * 70)


# ==================================================
# 17. TEST SEARCH QUERIES
# ==================================================

queries = [
    "machine learning and neural networks",
    "quantum mechanics and physical systems",
    "mathematical models and numerical simulations"
]

# Add a dataset-specific query

queries.append(
    str(longest_articles.iloc[0]["title"])
)

search_comparison = []

for query in queries:

    print("\n" + "=" * 70)
    print(f"QUERY: {query}")
    print("=" * 70)

    query_vector = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    fixed_results = search_chunks(
        fixed_index,
        query_vector
    )

    semantic_results = search_chunks(
        semantic_index,
        query_vector
    )

    print_search_results(
        fixed_results,
        "FIXED-SIZE SEARCH"
    )

    print_search_results(
        semantic_results,
        "SEMANTIC CHUNK SEARCH"
    )

    fixed_matches = fixed_results["matches"]

    semantic_matches = semantic_results["matches"]

    fixed_ids = {
        m["metadata"]["arxiv_id"]
        for m in fixed_matches
    }

    semantic_ids = {
        m["metadata"]["arxiv_id"]
        for m in semantic_matches
    }

    fixed_mean = (
        np.mean([
            m["score"]
            for m in fixed_matches
        ])
        if fixed_matches
        else np.nan
    )

    semantic_mean = (
        np.mean([
            m["score"]
            for m in semantic_matches
        ])
        if semantic_matches
        else np.nan
    )

    search_comparison.append({
        "Query": query,
        "Fixed mean score": round(
            fixed_mean, 6
        ),
        "Semantic mean score": round(
            semantic_mean, 6
        ),
        "Fixed unique papers": len(
            fixed_ids
        ),
        "Semantic unique papers": len(
            semantic_ids
        ),
        "Common papers": len(
            fixed_ids & semantic_ids
        )
    })


# ==================================================
# 18. FINAL COMPARISON
# ==================================================

print("\n" + "=" * 70)
print("FINAL SEARCH COMPARISON")
print("=" * 70)

comparison_df = pd.DataFrame(
    search_comparison
)

print(
    comparison_df.to_string(index=False)
)


# ==================================================
# 19. SAVE LOCAL RESULTS
# ==================================================

os.makedirs(
    "results",
    exist_ok=True
)

statistics.to_csv(
    "results/chunking_statistics.csv",
    index=False
)

overlap_df.to_csv(
    "results/overlap_experiment.csv",
    index=False
)

comparison_df.to_csv(
    "results/chunking_search_comparison.csv",
    index=False
)

pd.DataFrame([
    {
        "id": record["id"],
        **record["metadata"]
    }
    for record in fixed_chunks
]).to_csv(
    "results/fixed_chunks.csv",
    index=False
)

pd.DataFrame([
    {
        "id": record["id"],
        **record["metadata"]
    }
    for record in semantic_chunks
]).to_csv(
    "results/semantic_chunks.csv",
    index=False
)


# ==================================================
# 20. FINAL RESULTS
# ==================================================

print("\n" + "=" * 70)
print("FINAL RESULTS")
print("=" * 70)

print(
    f"Articles: {NUM_ARTICLES}"
)

print(
    f"Fixed-size chunks: "
    f"{len(fixed_chunks)}"
)

print(
    f"Semantic chunks: "
    f"{len(semantic_chunks)}"
)

print(
    f"Vector dimension: {VECTOR_DIM}"
)

print(
    f"Fixed index: {FIXED_INDEX}"
)

print(
    f"Semantic index: {SEMANTIC_INDEX}"
)

print(
    f"Test queries: {len(queries)}"
)

print(
    "\nРезультати збережено в results/"
)

print(
    "Chunking та пошук завершено!"
)