from ragengine.evaluation.metrics import first_relevant_rank
from ragengine.generation.answerer import REFUSAL, validate
from ragengine.retrieval.fusion import reciprocal_rank_fusion
from ragengine.retrieval.sparse import BM25Index, tokenize
from ragengine.schemas import Chunk, Hit


def make(id_: str, text: str = "x") -> Chunk:
    return Chunk(id=id_, source="a.pdf", index=0, text=text, pages=[1])


HITS = [Hit(chunk=make(i), score=1) for i in "abc"]


def test_tokenizer():
    assert tokenize("Revenue was $1,234.50 in Q3") == ["revenue", "1234.50", "q3"]
    assert tokenize("top-k") == ["top-k", "top", "k"]


def test_bm25_finds_exact_code():
    index = BM25Index([
        make("1", "error E404 page missing"),
        make("2", "error E500 server"),
        make("3", "billing guide"),
    ])
    assert index.search("E500", 5)[0].chunk.id == "2"
    assert index.search("the of", 5) == []


def test_rrf_rewards_agreement():
    a, b, c = HITS
    fused = reciprocal_rank_fusion({"dense": [a, b], "bm25": [b, c]}, 60, 3)
    assert fused[0].chunk.id == "b"


def test_citations():
    good = validate("Sales rose [1, 3].", HITS)
    assert [c.number for c in good.citations] == [1, 3]
    assert validate("Sales rose [9].", HITS).text == REFUSAL
    assert validate("Sales rose.", HITS).refused


def test_first_relevant_rank():
    assert first_relevant_rank(HITS, "a.pdf", [1]) == 1
    assert first_relevant_rank(HITS, "a.pdf", [2]) == 0
