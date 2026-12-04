"""Deterministic offline fixture searcher and scraper for mock CLI/pipeline runs.

Inherits from DuckDuckGoSearcher and ContentScraper so ResearchAgent still runs
query cleaning, domain diversity filtering, HTML body parsing, metadata extraction,
and verbatim claim extraction without performing any network I/O.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .scraper import ContentScraper
from .search_engine import DuckDuckGoSearcher

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FixtureDocument:
    """Represents a locally stored web page fixture for offline mock retrieval."""

    url: str
    title: str
    published_date: str
    keywords: Tuple[str, ...]
    html: str
    is_retry_source: bool = False


def _build_html(title: str, published_date: str, paragraphs: Sequence[str]) -> str:
    body_parts = "\n    ".join(f"<p>{p}</p>" for p in paragraphs)
    return (
        "<!DOCTYPE html>\n"
        "<html>\n"
        "<head>\n"
        f"  <title>{title}</title>\n"
        f'  <meta name="date" content="{published_date}" />\n'
        "</head>\n"
        "<body>\n"
        "  <article>\n"
        f"    <h1>{title}</h1>\n"
        f"    {body_parts}\n"
        "  </article>\n"
        "</body>\n"
        "</html>"
    )


_DEFAULT_FIXTURES: Tuple[FixtureDocument, ...] = (
    # --- PostgreSQL vs MongoDB: ACID & Multi-tenant guarantees (SUB-001) ---
    FixtureDocument(
        url="https://www.postgresql.org/docs/16/transaction-iso.html",
        title="PostgreSQL 16 Documentation: Transaction Isolation and MVCC",
        published_date="2024-09-12",
        keywords=(
            "postgresql", "postgres", "acid", "transaction", "transactions",
            "isolation", "mvcc", "saas", "multi-tenant", "multitenant", "guarantees",
        ),
        html=_build_html(
            "PostgreSQL 16 Documentation: Transaction Isolation and MVCC",
            "2024-09-12",
            [
                "PostgreSQL provides strict ACID transaction compliance with serializable snapshot isolation across multi-tenant SaaS databases.",
                "PostgreSQL supports Multiversion Concurrency Control so concurrent readers never block writers during relational updates.",
                "PostgreSQL 16 improves vacuum freezing performance and reduces index bloat under heavy transactional write concurrency.",
            ],
        ),
    ),
    FixtureDocument(
        url="https://www.mongodb.com/docs/manual/core/transactions/",
        title="MongoDB Manual: Multi-Document ACID Transactions",
        published_date="2024-01-10",
        keywords=(
            "mongodb", "mongo", "acid", "transaction", "transactions",
            "multi-document", "saas", "multi-tenant", "guarantees", "isolation",
        ),
        html=_build_html(
            "MongoDB Manual: Multi-Document ACID Transactions",
            "2024-01-10",
            [
                "MongoDB supports multi-document ACID transactions across distributed replica sets and sharded clusters since version 4.2.",
                "MongoDB provides snapshot isolation guarantees within multi-document transactions when all participating shards commit cleanly.",
            ],
        ),
    ),
    FixtureDocument(
        url="https://www.enterprisedb.com/blog/postgresql-acid-mvcc-architecture",
        title="EnterpriseDB Architecture Review: PostgreSQL ACID and SaaS Workloads",
        published_date="2024-06-18",
        keywords=(
            "postgresql", "mongodb", "acid", "transaction", "mvcc",
            "benchmark", "evidence", "guide", "documentation", "saas",
        ),
        is_retry_source=True,
        html=_build_html(
            "EnterpriseDB Architecture Review: PostgreSQL ACID and SaaS Workloads",
            "2024-06-18",
            [
                "EnterpriseDB architectural reviews confirm PostgreSQL provides full ACID guarantees via write-ahead logging and MVCC snapshots.",
                "PostgreSQL enforces foreign key integrity and strict relational constraints across multi-tenant SaaS schemas without application-level joins.",
            ],
        ),
    ),
    # --- PostgreSQL vs MongoDB: Scaling & Write Throughput (SUB-002) ---
    FixtureDocument(
        url="https://www.vldb.org/pvldb/vol14/benchmarks-nosql-rdbms.html",
        title="VLDB Benchmark: Distributed Transaction Latency in Document vs Relational Stores",
        published_date="2023-08-15",
        keywords=(
            "scaling", "horizontal", "vertical", "benchmarks", "benchmark",
            "write", "workloads", "mongodb", "postgresql", "sharding", "latency",
        ),
        html=_build_html(
            "VLDB Benchmark: Distributed Transaction Latency in Document vs Relational Stores",
            "2023-08-15",
            [
                "Independent testing demonstrates that distributed transactions across sharded MongoDB clusters incur latency penalties under write contention.",
                "Single-node unindexed document writes in MongoDB scale efficiently when cross-shard coordination is not required.",
            ],
        ),
    ),
    FixtureDocument(
        url="https://www.percona.com/blog/postgresql-partitioning-write-scaling",
        title="Percona Engineering: PostgreSQL Write Scaling and Partitioning",
        published_date="2024-03-22",
        keywords=(
            "scaling", "horizontal", "vertical", "benchmarks", "benchmark",
            "write", "workloads", "postgresql", "partitioning", "mongodb",
        ),
        html=_build_html(
            "Percona Engineering: PostgreSQL Write Scaling and Partitioning",
            "2024-03-22",
            [
                "PostgreSQL improves vertical and write scaling throughput through declarative table partitioning and Citus horizontal sharding extensions.",
                "PostgreSQL handles complex analytical queries and relational aggregations reliably on multi-terabyte operational tables.",
            ],
        ),
    ),
    FixtureDocument(
        url="https://cloud.google.com/architecture/postgres-vs-mongo-scale",
        title="Google Cloud Architecture: Comparing PostgreSQL and MongoDB Scaling",
        published_date="2024-04-05",
        keywords=(
            "scaling", "horizontal", "benchmarks", "benchmark", "evidence",
            "guide", "documentation", "mongodb", "postgresql", "write",
        ),
        is_retry_source=True,
        html=_build_html(
            "Google Cloud Architecture: Comparing PostgreSQL and MongoDB Scaling",
            "2024-04-05",
            [
                "MongoDB offers native horizontal sharding with automatic shard-key routing for geo-distributed high-throughput write workloads.",
                "PostgreSQL scales vertically cleanly and supports read replicas for heavy SaaS read-to-write traffic patterns.",
            ],
        ),
    ),
    # --- PostgreSQL JSONB vs MongoDB BSON & Schema Flexibility (SUB-003) ---
    FixtureDocument(
        url="https://www.postgresql.org/docs/16/datatype-json.html",
        title="PostgreSQL 16 Documentation: JSON and JSONB Data Types",
        published_date="2024-09-12",
        keywords=(
            "json", "jsonb", "document", "querying", "schema", "flexibility",
            "postgresql", "mongodb", "gin", "indexing",
        ),
        html=_build_html(
            "PostgreSQL 16 Documentation: JSON and JSONB Data Types",
            "2024-09-12",
            [
                "PostgreSQL provides binary JSONB storage with GIN indexing for fast querying of semi-structured nested documents.",
                "PostgreSQL supports combining relational columns and JSONB attributes in a single atomic SQL query.",
            ],
        ),
    ),
    FixtureDocument(
        url="https://aws.amazon.com/blogs/database/mongodb-schema-flexibility-bson/",
        title="AWS Database Blog: MongoDB Schema Flexibility and BSON Documents",
        published_date="2024-02-19",
        keywords=(
            "json", "jsonb", "bson", "document", "querying", "schema",
            "flexibility", "mongodb", "postgresql",
        ),
        html=_build_html(
            "AWS Database Blog: MongoDB Schema Flexibility and BSON Documents",
            "2024-02-19",
            [
                "MongoDB features native BSON document storage and dynamic per-collection schema validation for rapidly evolving payloads.",
                "MongoDB reduces schema migration overhead when nested document attributes change frequently across microservices.",
            ],
        ),
    ),
    FixtureDocument(
        url="https://db-engines.com/en/blog_post/104/json-relational-document-comparison",
        title="DB-Engines Evaluation: PostgreSQL JSONB Compared with MongoDB",
        published_date="2024-07-11",
        keywords=(
            "json", "jsonb", "bson", "document", "schema", "postgresql",
            "mongodb", "benchmark", "evidence", "guide", "documentation",
        ),
        is_retry_source=True,
        html=_build_html(
            "DB-Engines Evaluation: PostgreSQL JSONB Compared with MongoDB",
            "2024-07-11",
            [
                "DB-Engines evaluations confirm PostgreSQL supports indexed JSONB document queries alongside strong relational integrity.",
                "MongoDB provides built-in document aggregation pipelines tailored for hierarchical JSON workloads.",
            ],
        ),
    ),
    # --- PostgreSQL Release & History ---
    FixtureDocument(
        url="https://www.postgresql.org/about/history/",
        title="PostgreSQL Project: History and Release Timeline",
        published_date="2024-01-15",
        keywords=(
            "postgresql", "postgres", "release", "released", "year",
            "1996", "history", "founded", "berkeley",
        ),
        html=_build_html(
            "PostgreSQL Project: History and Release Timeline",
            "2024-01-15",
            [
                "PostgreSQL is an open source object-relational database originally derived from POSTGRES at UC Berkeley and first released under the PostgreSQL name in 1996.",
                "PostgreSQL supports ANSI SQL standards, extensibility, and transactional integrity across modern production systems.",
            ],
        ),
    ),
    FixtureDocument(
        url="https://www.britannica.com/technology/PostgreSQL",
        title="Britannica Technology Reference: PostgreSQL Database System",
        published_date="2023-11-04",
        keywords=(
            "postgresql", "postgres", "release", "released", "year",
            "1996", "history", "berkeley", "database",
        ),
        html=_build_html(
            "Britannica Technology Reference: PostgreSQL Database System",
            "2023-11-04",
            [
                "PostgreSQL evolved from the POSTGRES research project in 1996 and supports SQL compliance and custom data types.",
                "PostgreSQL provides reliability and standards compliance for enterprise relational data management.",
            ],
        ),
    ),
    # --- VIT (Vellore Institute of Technology) ---
    FixtureDocument(
        url="https://vit.ac.in/about-vit",
        title="Vellore Institute of Technology Official University Overview",
        published_date="2024-05-01",
        keywords=(
            "vit", "vellore", "institute", "technology", "school",
            "university", "ugc", "deemed", "india",
        ),
        html=_build_html(
            "Vellore Institute of Technology Official University Overview",
            "2024-05-01",
            [
                "Vellore Institute of Technology is a private deemed university recognized under Section 3 of the UGC Act in India.",
                "Vellore Institute of Technology is organized into internal academic schools such as the School of Computer Science and Engineering.",
            ],
        ),
    ),
    FixtureDocument(
        url="https://www.nirfindia.org/Rankings/2024/UniversityRanking.html",
        title="NIRF India Rankings: University Category Overview",
        published_date="2024-08-12",
        keywords=(
            "vit", "vellore", "university", "school", "ranking", "engineering",
        ),
        html=_build_html(
            "NIRF India Rankings: University Category Overview",
            "2024-08-12",
            [
                "Vellore Institute of Technology is evaluated within the national university ranking framework rather than K-12 secondary schooling.",
                "Vellore Institute of Technology offers undergraduate and doctoral engineering degree programs across multiple campuses.",
            ],
        ),
    ),
    # --- FastAPI vs Django / Python Web ---
    FixtureDocument(
        url="https://fastapi.tiangolo.com/features/",
        title="FastAPI Official Features and Asynchronous Architecture",
        published_date="2024-06-10",
        keywords=(
            "fastapi", "django", "python", "asgi", "async", "api", "pydantic",
        ),
        html=_build_html(
            "FastAPI Official Features and Asynchronous Architecture",
            "2024-06-10",
            [
                "FastAPI provides asynchronous request handling over ASGI and automatic OpenAPI schema validation powered by Pydantic.",
                "FastAPI offers high API throughput and interactive Swagger documentation out of the box for Python web services.",
            ],
        ),
    ),
    FixtureDocument(
        url="https://docs.djangoproject.com/en/5.0/intro/overview/",
        title="Django 5.0 Documentation: Framework Overview",
        published_date="2024-04-12",
        keywords=(
            "django", "fastapi", "python", "orm", "framework", "admin",
        ),
        html=_build_html(
            "Django 5.0 Documentation: Framework Overview",
            "2024-04-12",
            [
                "Django is a batteries-included Python web framework that provides an integrated ORM, admin interface, and authentication module.",
                "Django supports rapid relational schema migrations and built-in security protections against CSRF and SQL injection.",
            ],
        ),
    ),
)


class OfflineFixtureScraper(ContentScraper):
    """Offline ContentScraper that reads local HTML fixtures and parses them via ContentScraper.parse_html."""

    def __init__(self, html_by_url: Optional[Dict[str, str]] = None, timeout: float = 10.0) -> None:
        super().__init__(timeout=timeout)
        self.html_by_url: Dict[str, str] = dict(html_by_url or {})

    def scrape_url(self, url: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        html_content = self.html_by_url.get(url)
        if not html_content:
            logger.warning(f"Offline fixture not found for URL: {url}")
            return None, None, None
        return self.parse_html(html_content, url)


class OfflineFixtureSearcher(DuckDuckGoSearcher):
    """Deterministic offline DuckDuckGoSearcher backed by locally defined HTML fixtures."""

    def __init__(
        self,
        fixtures: Optional[Sequence[FixtureDocument]] = None,
        max_per_domain: int = 2,
    ) -> None:
        self.fixtures: List[FixtureDocument] = (
            list(_DEFAULT_FIXTURES) if fixtures is None else list(fixtures)
        )
        html_by_url = {doc.url: doc.html for doc in self.fixtures}
        super().__init__(
            scraper=OfflineFixtureScraper(html_by_url=html_by_url),
            max_per_domain=max_per_domain,
        )

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    def search_query(self, query: str, max_results: int = 10, retries: int = 3) -> List[dict]:
        """Select deterministic local fixture results matching the query with zero network calls."""
        if not self.fixtures or not query or not query.strip():
            return []

        tokens = self._tokenize(query)
        is_retry_hint = bool(tokens & {"benchmark", "evidence", "guide", "documentation"})
        generic_hints = {
            "benchmark", "benchmarks", "evidence", "guide", "documentation",
            "architecture", "performance", "overview", "comparison",
            "review", "engineering", "manual", "vs",
        }
        content_tokens = tokens - generic_hints

        scored: List[Tuple[Tuple[int, int, int], int, FixtureDocument]] = []
        for idx, doc in enumerate(self.fixtures):
            keyword_set = {k.lower() for k in doc.keywords} - generic_hints
            title_tokens = self._tokenize(doc.title) - generic_hints

            core_overlap = len(content_tokens & keyword_set)
            title_overlap = len(content_tokens & title_tokens)
            retry_overlap = len((tokens & generic_hints) & {k.lower() for k in doc.keywords})

            if core_overlap == 0:
                continue

            # Prioritize retry sources for retry queries and primary sources for initial searches.
            retry_priority = 1 if (is_retry_hint and doc.is_retry_source) or (
                not is_retry_hint and not doc.is_retry_source
            ) else 0
            score_key = (
                retry_priority,
                core_overlap * 3 + title_overlap + retry_overlap,
                -idx,
            )
            scored.append((score_key, idx, doc))

        if not scored:
            logger.warning(f"No offline fixture results matched query: '{query}'")
            return []

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "href": doc.url,
                "title": doc.title,
                "body": doc.title,
            }
            for _, _, doc in scored[:max_results]
        ]
