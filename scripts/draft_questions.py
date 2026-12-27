"""Draft benchmark questions. A human must check every one before use."""
import json
import random
import time
from pathlib import Path

from openai import OpenAI

from ragengine.config import Settings
from ragengine.retrieval.dense import DenseStore

COUNT = 24
PROMPT = """Write one question a real reader might ask that this passage answers.
It must make sense without seeing the passage, name the company and quarter, and
avoid copying the passage's wording. Return JSON with the keys "question" and
"reference" (a short, complete answer based only on the passage).

Passage:
"""


def main() -> None:
    settings = Settings()
    store = DenseStore(settings)
    chunks = [c for c in store.all_chunks() if len(c.text) > 300 and c.pages]
    store.close()

    random.seed(42)
    random.shuffle(chunks)
    tables = [c for c in chunks if c.has_table][:COUNT // 3]
    prose = [c for c in chunks if not c.has_table][:COUNT - len(tables)]

    client = OpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.require_key(),
        max_retries=5,
    )
    output = Path("eval/draft.jsonl")
    output.parent.mkdir(exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        for chunk in tables + prose:
            try:
                response = client.chat.completions.create(
                    model=settings.llm_name,
                    max_tokens=2048,
                    response_format={"type": "json_object"},
                    messages=[{"role": "user", "content": PROMPT + chunk.source + "\n\n" + chunk.text}],
                )
                draft = json.loads(response.choices[0].message.content)
                row = {
                    "question": draft["question"],
                    "reference": draft["reference"],
                    "source": chunk.source,
                    "gold_pages": chunk.pages,
                    "type": "table" if chunk.has_table else "text",
                }
            except Exception as error:   # noqa: BLE001 - skip and continue
                print(f"Skipped one: {error}")
                continue
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()
            print(row["question"])
            time.sleep(10)   # stay under the tokens-per-minute limit
    print("\nCheck every line, then save the good ones as eval/golden.jsonl")


if __name__ == "__main__":
    main()
