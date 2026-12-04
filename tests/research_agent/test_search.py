"""Unit and integration tests for Search Engine, Scraper, and Domain Diversity Filter."""

import pytest
from src.research_agent.scraper import ContentScraper
from src.research_agent.search_engine import DuckDuckGoSearcher, search_sources


def test_scraper_domain_extraction():
    scraper = ContentScraper()
    assert scraper.extract_domain("https://www.postgresql.org/docs/16/") == "postgresql.org"
    assert scraper.extract_domain("http://docs.mongodb.com/manual/") == "docs.mongodb.com"
    assert scraper.extract_domain("https://github.com/vllm-project/vllm") == "github.com"


def test_scraper_html_stripping():
    scraper = ContentScraper()
    sample_html = """
    <!DOCTYPE html>
    <html>
      <head>
        <title>PostgreSQL 16 Performance Guide</title>
      </head>
      <body>
        <nav><a href="/home">Home</a><a href="/login">Login</a></nav>
        <aside class="advertisement">Buy our cloud hosting today!</aside>
        <article>
          <h1>PostgreSQL 16 Performance Guide</h1>
          <p>PostgreSQL 16 introduces enhanced query parallelism and optimized hash join execution.
             These optimizations significantly improve the throughput of analytical queries on multi-gigabyte datasets.
             Additionally, vacuum processing has been overhauled to minimize lock contention during continuous bulk writes.</p>
        </article>
        <footer>Copyright 2026 Database News. All rights reserved.</footer>
      </body>
    </html>
    """
    title, raw_text, published_date = scraper.parse_html(sample_html, "https://example.com/pg-guide")
    assert title == "PostgreSQL 16 Performance Guide"
    assert raw_text is not None
    assert "query parallelism" in raw_text
    assert "Buy our cloud hosting" not in raw_text


def test_domain_diversity_filter():
    searcher = DuckDuckGoSearcher(max_per_domain=2)
    mock_results = [
        {"href": "https://mongodb.com/docs/1", "title": "Doc 1"},
        {"href": "https://mongodb.com/docs/2", "title": "Doc 2"},
        {"href": "https://mongodb.com/docs/3", "title": "Doc 3"},
        {"href": "https://postgresql.org/page1", "title": "PG 1"},
        {"href": "https://vldb.org/paper1", "title": "VLDB 1"},
        {"href": "https://postgresql.org/page2", "title": "PG 2"},
        {"href": "https://postgresql.org/page3", "title": "PG 3"},
    ]

    filtered = searcher.filter_by_domain_diversity(mock_results, target_n=4)
    domains = [searcher.scraper.extract_domain(item["href"]) for item in filtered]

    from collections import Counter
    counts = Counter(domains)
    for domain, count in counts.items():
        assert count <= 2, f"Domain {domain} exceeded max_per_domain: {count}"

    assert len(filtered) == 4
