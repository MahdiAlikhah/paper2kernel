"""Resolve a paper reference (arXiv id, URL, or free text) into source text."""
import io
import re
import urllib.request
import xml.etree.ElementTree as ET
from typing import Optional

ARXIV_API = "http://export.arxiv.org/api/query"
ARXIV_NS = {"a": "http://www.w3.org/2005/Atom"}
MAX_PDF_PAGES = 12


def _arxiv_id(ref: str) -> Optional[str]:
    """Pull an arXiv id out of a bare id or any arXiv URL."""
    ref = ref.strip()
    if re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?", ref):
        return ref
    if re.fullmatch(r"[a-z\-]+(\.[A-Z]{2})?/\d{7}(v\d+)?", ref):
        return ref
    m = re.search(r"arxiv\.org/(?:abs|pdf)/([^\s?#]+?)(?:\.pdf)?$", ref)
    return m.group(1) if m else None


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _metadata(arxiv_id: str) -> dict:
    url = f"{ARXIV_API}?id_list={arxiv_id}&max_results=1"
    with urllib.request.urlopen(url, timeout=30) as resp:
        root = ET.fromstring(resp.read())
    entry = root.find("a:entry", ARXIV_NS)
    if entry is None:
        raise ValueError(f"arXiv returned no entry for '{arxiv_id}'")
    title = _clean(entry.findtext("a:title", "", ARXIV_NS))
    if not title or title.lower().startswith("error"):
        raise ValueError(f"arXiv has no paper with id '{arxiv_id}'")
    return {
        "id": arxiv_id,
        "title": title,
        "summary": _clean(entry.findtext("a:summary", "", ARXIV_NS)),
        "published": (entry.findtext("a:published", "", ARXIV_NS) or "")[:10],
        "authors": [
            _clean(a.findtext("a:name", "", ARXIV_NS))
            for a in entry.findall("a:author", ARXIV_NS)
        ],
    }


def _pdf_text(arxiv_id: str) -> str:
    """Full text of the paper. First pages only: methods and notation live there."""
    url = f"https://arxiv.org/pdf/{arxiv_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "paper2kernel/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read()

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw))
    pages = []
    for page in reader.pages[:MAX_PDF_PAGES]:
        pages.append(page.extract_text() or "")
    text = "\n\n".join(pages)
    if len(text.strip()) < 200:
        raise ValueError(
            f"Could not extract text from '{arxiv_id}' (likely a scanned PDF)."
        )
    # ponytail: hard page cap keeps the prompt bounded; raise if long papers lose method.
    return text


def fetch_paper(ref: str) -> dict:
    """Turn an arXiv id/URL/text into {title, source, meta}.

    Anything without an arXiv id is treated as a plain idea and returned as-is,
    so the same input box handles "1706.03762" and "a bloom filter for X".
    """
    arxiv_id = _arxiv_id(ref)
    if not arxiv_id:
        return {"title": ref.strip()[:80], "source": ref, "meta": None}

    meta = _metadata(arxiv_id)
    try:
        body = _pdf_text(arxiv_id)
    except Exception as exc:
        # Abstract-only still works, just with a weaker spec.
        body = f"TITLE: {meta['title']}\n\nABSTRACT:\n{meta['summary']}"
        meta["pdf_error"] = f"{type(exc).__name__}: {exc}"

    source = (
        f"TITLE: {meta['title']}\n"
        f"AUTHORS: {', '.join(meta['authors'][:6])}\n"
        f"PUBLISHED: {meta['published']}\n\n"
        f"ABSTRACT:\n{meta['summary']}\n\n"
        f"FULL TEXT:\n{body}"
    )
    return {"title": meta["title"], "source": source, "meta": meta}


def fetch_paper_ablation(ref: str, mode: str) -> dict:
    """Ablated source for memorisation measurement.

    mode 'title': only the paper title reaches the agent. Anything it then
    produces comes from memory, not reading.
    mode 'abstract': title + abstract, no full text.
    mode 'full': the normal fetch_paper source.
    """
    if mode == "full":
        return fetch_paper(ref)
    if mode not in ("title", "abstract"):
        raise ValueError(f"unknown ablation mode: {mode!r}")
    arxiv_id = _arxiv_id(ref)
    if not arxiv_id:
        raise ValueError("ablation needs an arXiv id or URL")
    meta = _metadata(arxiv_id)
    if mode == "title":
        source = f"TITLE: {meta['title']}"
    else:
        source = f"TITLE: {meta['title']}\n\nABSTRACT:\n{meta['summary']}"
    return {"title": meta["title"], "source": source, "meta": meta}


if __name__ == "__main__":
    import sys

    r = fetch_paper(sys.argv[1] if len(sys.argv) > 1 else "1706.03762")
    print("title:", r["title"])
    print("meta:", {k: v for k, v in (r["meta"] or {}).items() if k != "summary"})
    print("source chars:", len(r["source"]))
    print("head:", r["source"][:300].replace("\n", " | "))
