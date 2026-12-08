"""One shared, label-free chat prompt for generation and teacher forcing."""

from __future__ import annotations

from typing import Any

PROMPT_VERSION = "rag-json-v1"


SYSTEM_INSTRUCTION = (
    "Answer the question using the provided documents. Give a short answer. "
    'Return only a JSON object with an "answer" string and a "sources" array '
    "of document IDs used to answer the question, for example: "
    '{"answer": "short answer", "sources": ["D1"]}.'
)


def build_messages(question: str, documents: list[dict]) -> list[dict[str, str]]:
    blocks = []
    for document in documents:
        text = "".join(sentence["text"] for sentence in document["sentences"])
        blocks.append(f"[{document['doc_id']}] {document['title']}\n{text}")
    user = "Documents:\n" + "\n\n".join(blocks) + "\n\nQuestion: " + question
    return [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": user},
    ]


def render_prompt(tokenizer: Any, question: str, documents: list[dict]) -> str:
    return tokenizer.apply_chat_template(
        build_messages(question, documents), tokenize=False, add_generation_prompt=True
    )
