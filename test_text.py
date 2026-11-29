from framepulse.text import BM25, content_tokens, jaccard


def test_content_tokens_drop_filler():
    assert content_tokens("Find the slide explaining binary search") == ["binary", "search"]


def test_jaccard_edge_cases():
    assert jaccard(set(), set()) == 1.0
    assert jaccard({"a"}, set()) == 0.0
    assert jaccard({"a", "b"}, {"b", "c"}) == 1 / 3


def test_bm25_ranks_matching_document_first():
    docs = [content_tokens(t) for t in [
        "SELECT name FROM orders JOIN customers", "integration by parts", "binary search code"]]
    s = BM25(docs).score(content_tokens("sql join query orders"))
    assert s.index(max(s)) == 0
    assert s[1] == 0.0
