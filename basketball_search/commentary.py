import re
from functools import lru_cache
from pathlib import Path

from .generation import generate

ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPT = ROOT / "commentary-qa" / "transcript.txt"
SEGMENT = re.compile(r"^\[(\d+:[0-5]\d) - (\d+:[0-5]\d)\]")
QUERY_OFFSET = re.compile(r"\b(?:\d+:)?\d{1,2}:[0-5]\d\b")
DEMO_QUESTION = "Who took the three-pointer described around 1:10:33 in the broadcast?"


@lru_cache(maxsize=1)
def transcript():
    return TRANSCRIPT.read_text(encoding="utf-8")


def offset_seconds(value):
    seconds = 0
    for part in value.split(":"):
        seconds = seconds * 60 + int(part)
    return seconds


@lru_cache(maxsize=1)
def semantic_index():
    from sentence_transformers import SentenceTransformer

    words = transcript().split()
    chunks = [" ".join(words[i:i + 500]) for i in range(0, len(words), 500)]
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedder.encode(chunks, normalize_embeddings=True, batch_size=32)
    return chunks, embedder, embeddings


def evidence_for(query, k=6):
    requested = QUERY_OFFSET.search(query)
    if requested is None:
        chunks, embedder, embeddings = semantic_index()
        query_vector = embedder.encode([query], normalize_embeddings=True)[0]
        ranked = (-(embeddings @ query_vector)).argsort()[:k]
        return "\n\n".join(chunks[index] for index in ranked)

    target = offset_seconds(requested.group())
    nearby = []
    for line in transcript().splitlines():
        bounds = SEGMENT.match(line)
        if bounds:
            start, end = map(offset_seconds, bounds.groups())
            if start <= target + 8 and end >= target - 8:
                nearby.append(line)
    return "\n".join(nearby)


def answer_question(query):
    if not query.strip():
        return "Enter a question about the broadcast.", ""
    evidence = evidence_for(query)
    if not evidence:
        return "No transcript segments were found at that broadcast offset.", evidence
    messages = [
        {"role": "system", "content": (
            "Answer the question using only the supplied broadcast transcript. "
            "Be concise and cite the timestamp of the supporting excerpt. "
            "If the transcript is insufficient, say so."
        )},
        {"role": "user", "content": f"Question: {query}\n\nTranscript:\n{evidence}"},
    ]
    return generate(messages, max_new_tokens=160), evidence
