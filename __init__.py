"""
data/__init__.py
================
Pre-Training Data Pipeline
- Data collection: manual crawling + Common Crawl simulation
- Data cleaning: RefinedWeb / Dolma / FineWeb-style heuristics
"""

import re
import hashlib
import unicodedata
from dataclasses import dataclass, field
from typing import Iterator
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup


# ---------------------------------------------------------------------------
# Data Collection
# ---------------------------------------------------------------------------

@dataclass
class Document:
    url: str
    text: str
    source: str  # "crawl" | "common_crawl"

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    @property
    def fingerprint(self) -> str:
        return hashlib.md5(self.text.encode()).hexdigest()


class WebCrawler:
    """
    Minimal single-domain web crawler.
    Simulates manual data collection (like C4 or FineWeb sourcing).
    """

    def __init__(self, seed_urls: list[str], max_pages: int = 10):
        self.seed_urls = seed_urls
        self.max_pages = max_pages
        self.visited: set[str] = set()

    def _fetch(self, url: str) -> str | None:
        try:
            resp = requests.get(url, timeout=5, headers={"User-Agent": "LLMBot/1.0"})
            if resp.status_code == 200 and "text/html" in resp.headers.get("Content-Type", ""):
                return resp.text
        except Exception:
            pass
        return None

    def _extract_text(self, html: str) -> str:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return " ".join(soup.get_text(separator=" ").split())

    def _extract_links(self, html: str, base_url: str) -> list[str]:
        soup = BeautifulSoup(html, "html.parser")
        links = []
        for a in soup.find_all("a", href=True):
            href = urljoin(base_url, a["href"])
            if urlparse(href).netloc == urlparse(base_url).netloc:
                links.append(href)
        return links

    def crawl(self) -> Iterator[Document]:
        queue = list(self.seed_urls)
        while queue and len(self.visited) < self.max_pages:
            url = queue.pop(0)
            if url in self.visited:
                continue
            self.visited.add(url)
            html = self._fetch(url)
            if html:
                text = self._extract_text(html)
                if text:
                    yield Document(url=url, text=text, source="crawl")
                queue.extend(self._extract_links(html, url))


class CommonCrawlSimulator:
    """
    Simulates streaming documents from Common Crawl WARC shards.
    In production this would stream real WARC files from S3.
    """

    SAMPLE_TEXTS = [
        "The transformer architecture revolutionized natural language processing by introducing self-attention mechanisms.",
        "Large language models are trained on massive corpora of internet text spanning billions of documents.",
        "Byte-pair encoding is a subword tokenization algorithm that balances vocabulary size and coverage.",
        "Reinforcement learning from human feedback aligns language models with human preferences.",
        "Beam search explores multiple candidate sequences simultaneously to find higher-quality outputs.",
        "The attention mechanism allows each token to attend to every other token in the sequence.",
        "Proximal Policy Optimization is a stable and efficient reinforcement learning algorithm.",
        "Data quality often matters more than data quantity when training language models.",
        "Instruction tuning teaches models to follow natural language instructions effectively.",
        "Constitutional AI is an approach to training helpful, harmless, and honest AI systems.",
    ]

    def stream(self, n: int = 20) -> Iterator[Document]:
        import random
        for i in range(n):
            text = random.choice(self.SAMPLE_TEXTS)
            # Simulate diverse document lengths
            text = " ".join([text] * random.randint(1, 5))
            yield Document(
                url=f"https://common-crawl.example/doc-{i}",
                text=text,
                source="common_crawl",
            )


# ---------------------------------------------------------------------------
# Data Cleaning  (RefinedWeb / Dolma / FineWeb style heuristics)
# ---------------------------------------------------------------------------

@dataclass
class CleaningConfig:
    min_words: int = 20
    max_words: int = 100_000
    min_mean_word_length: float = 3.0
    max_mean_word_length: float = 10.0
    max_symbol_to_word_ratio: float = 0.1
    max_duplicate_line_fraction: float = 0.3
    allowed_languages: list[str] = field(default_factory=lambda: ["en"])


class DataCleaner:
    """
    Applies multi-stage heuristic filtering similar to:
    - RefinedWeb: gopher quality signals
    - Dolma: URL and content filters
    - FineWeb: educational quality scoring
    """

    def __init__(self, config: CleaningConfig | None = None):
        self.config = config or CleaningConfig()
        self._seen_fingerprints: set[str] = set()

    # -- Heuristic filters --------------------------------------------------

    def _passes_length_filter(self, doc: Document) -> bool:
        wc = doc.word_count
        return self.config.min_words <= wc <= self.config.max_words

    def _passes_word_length_filter(self, doc: Document) -> bool:
        words = doc.text.split()
        if not words:
            return False
        mean_len = sum(len(w) for w in words) / len(words)
        return self.config.min_mean_word_length <= mean_len <= self.config.max_mean_word_length

    def _passes_symbol_ratio_filter(self, doc: Document) -> bool:
        symbols = sum(1 for c in doc.text if not c.isalnum() and not c.isspace())
        words = max(doc.word_count, 1)
        return (symbols / words) < self.config.max_symbol_to_word_ratio

    def _passes_duplicate_line_filter(self, doc: Document) -> bool:
        lines = [l.strip() for l in doc.text.splitlines() if l.strip()]
        if not lines:
            return False
        unique = len(set(lines))
        duplicate_fraction = 1 - unique / len(lines)
        return duplicate_fraction < self.config.max_duplicate_line_fraction

    def _is_duplicate(self, doc: Document) -> bool:
        fp = doc.fingerprint
        if fp in self._seen_fingerprints:
            return True
        self._seen_fingerprints.add(fp)
        return False

    # -- Text normalisation -------------------------------------------------

    def _normalize(self, text: str) -> str:
        # Unicode normalization
        text = unicodedata.normalize("NFC", text)
        # Remove control characters
        text = "".join(c for c in text if not unicodedata.category(c).startswith("C"))
        # Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()
        return text

    # -- Public API ---------------------------------------------------------

    def clean(self, documents: Iterator[Document]) -> Iterator[Document]:
        for doc in documents:
            if self._is_duplicate(doc):
                continue
            if not self._passes_length_filter(doc):
                continue
            if not self._passes_word_length_filter(doc):
                continue
            if not self._passes_symbol_ratio_filter(doc):
                continue
            if not self._passes_duplicate_line_filter(doc):
                continue
            cleaned_text = self._normalize(doc.text)
            yield Document(url=doc.url, text=cleaned_text, source=doc.source)


# ---------------------------------------------------------------------------
# Pipeline helper
# ---------------------------------------------------------------------------

def build_dataset(n_common_crawl: int = 50, seed_urls: list[str] | None = None) -> list[Document]:
    """Collect + clean documents from both sources."""
    crawler = WebCrawler(seed_urls=seed_urls or [], max_pages=0)  # skip live crawl if no seeds
    cc = CommonCrawlSimulator()
    cleaner = DataCleaner()

    raw = list(cc.stream(n_common_crawl))
    cleaned = list(cleaner.clean(iter(raw)))
    print(f"[data] Collected {len(raw)} docs → {len(cleaned)} after cleaning")
    return cleaned
