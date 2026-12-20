"""Checks the paper resolver without touching the network."""
import papers


def test_id_from_bare_and_urls():
    assert papers._arxiv_id("1706.03762") == "1706.03762"
    assert papers._arxiv_id("1706.03762v5") == "1706.03762v5"
    assert papers._arxiv_id("https://arxiv.org/abs/1706.03762") == "1706.03762"
    assert papers._arxiv_id("https://arxiv.org/pdf/1706.03762") == "1706.03762"
    assert papers._arxiv_id("https://arxiv.org/pdf/1706.03762.pdf") == "1706.03762"
    assert papers._arxiv_id("http://arxiv.org/abs/1706.03762v2") == "1706.03762v2"
    # old-style ids
    assert papers._arxiv_id("cs/0112017") == "cs/0112017"


def test_free_text_is_not_an_id():
    assert papers._arxiv_id("a bloom filter for genome data") is None
    assert papers._arxiv_id("Attention Is All You Need") is None
    assert papers._arxiv_id("") is None


def test_plain_text_passes_through(monkeypatch):
    """Non-arXiv input must not hit the network at all."""
    def boom(*a, **k):
        raise AssertionError("network should not be touched for plain text")

    monkeypatch.setattr(papers.urllib.request, "urlopen", boom)
    out = papers.fetch_paper("a streaming quantile sketch")
    assert out["meta"] is None
    assert out["source"] == "a streaming quantile sketch"
    assert out["title"].startswith("a streaming quantile sketch")


if __name__ == "__main__":
    test_id_from_bare_and_urls()
    test_free_text_is_not_an_id()
    print("id parsing OK")

    class MP:
        @staticmethod
        def setattr(obj, name, val):
            setattr(obj, name, val)

    orig = papers.urllib.request.urlopen
    test_plain_text_passes_through(MP)
    print("pass-through OK")
