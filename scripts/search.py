import argparse

from ragengine.config import Settings
from ragengine.retrieval.pipeline import Mode, RetrievalPipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    args = parser.parse_args()

    pipeline = RetrievalPipeline(Settings())
    try:
        pipeline.search("warm up")
        for mode in Mode:
            result = pipeline.search(args.query, mode)
            times = {k: round(v, 1) for k, v in result.timings_ms.items()}
            print(f"\n=== {mode.value} {times}")
            for n, hit in enumerate(result.hits, start=1):
                c = hit.chunk
                preview = " ".join(c.text.split())[:110]
                print(f"{n}. {c.source} p.{c.pages} {hit.ranks} | {preview}")
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
