"""High-quality, fail-soft HTML scraping and article text extraction using Trafilatura."""

from __future__ import annotations
import logging
import time
from typing import Dict, Optional, Set, Tuple
from urllib.parse import urlparse, urlunparse
import httpx

try:
    import trafilatura
except ImportError:
    trafilatura = None

from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36 (FactForge/1.0 Academic Research Bot)"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


class ContentScraper:
    """Scrapes raw web pages and extracts clean, readable article text without boilerplate."""

    PERMANENT_HTTP_FAILURES = frozenset({404, 410})
    TRANSIENT_HTTP_FAILURES = frozenset({408, 425, 429, 500, 502, 503, 504})

    def __init__(self, timeout: float = 10.0, max_transient_retries: int = 2):
        self.timeout = timeout
        self.max_transient_retries = max(1, int(max_transient_retries))
        self._unavailable_urls: Set[str] = set()
        self._failed_urls: Dict[str, str] = {}

    @staticmethod
    def _normalize_url(url: str) -> str:
        cleaned = (url or "").strip()
        if not cleaned:
            return ""
        parsed = urlparse(cleaned)
        scheme = parsed.scheme.lower()
        netloc = parsed.netloc.lower()
        path = parsed.path.rstrip("/") or "/" if parsed.path else ""
        return urlunparse((scheme, netloc, path, parsed.params, parsed.query, ""))

    def is_url_unavailable(self, url: str) -> bool:
        """Return True ONLY when a URL is permanently unavailable (HTTP 404/410)."""
        norm = self._normalize_url(url)
        return bool(norm) and norm in self._unavailable_urls

    def extract_domain(self, url: str) -> str:
        """Extracts clean root domain from URL."""
        try:
            parsed = urlparse(url)
            netloc = parsed.netloc.lower()
            if netloc.startswith("www."):
                netloc = netloc[4:]
            return netloc
        except Exception:
            return ""

    def scrape_url(self, url: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Synchronously downloads and extracts content from a URL with bounded transient retries."""
        norm_url = self._normalize_url(url)
        if norm_url and norm_url in self._unavailable_urls:
            logger.debug(f"Skipping cached unavailable URL ({self._failed_urls.get(norm_url, '404/410')}): {url}")
            return None, None, None

        html_content: Optional[str] = None
        for attempt in range(1, self.max_transient_retries + 1):
            try:
                with httpx.Client(
                    headers=DEFAULT_HEADERS,
                    timeout=self.timeout,
                    follow_redirects=True,
                    verify=False
                ) as client:
                    response = client.get(url)
                    if response.status_code in self.PERMANENT_HTTP_FAILURES:
                        if norm_url:
                            self._unavailable_urls.add(norm_url)
                            self._failed_urls[norm_url] = f"HTTP {response.status_code}"
                        logger.warning(f"HTTP {response.status_code} (marked unavailable) for URL: {url}")
                        return None, None, None
                    if response.status_code in self.TRANSIENT_HTTP_FAILURES:
                        if norm_url:
                            self._failed_urls[norm_url] = f"HTTP {response.status_code} (transient)"
                        if attempt < self.max_transient_retries:
                            time.sleep(min(0.5 * attempt, 1.5))
                            continue
                        logger.warning(f"Transient HTTP {response.status_code} persisted after {attempt} attempt(s) for URL: {url}")
                        return None, None, None
                    if response.status_code >= 400:
                        if norm_url:
                            self._failed_urls[norm_url] = f"HTTP {response.status_code}"
                        logger.warning(f"HTTP {response.status_code} for URL: {url}")
                        return None, None, None
                    html_content = response.text
                    break
            except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError, httpx.RequestError) as e:
                if norm_url:
                    self._failed_urls[norm_url] = f"{type(e).__name__}: {e}"
                if attempt < self.max_transient_retries:
                    time.sleep(min(0.5 * attempt, 1.5))
                    continue
                logger.warning(f"Transient network failure after {attempt} attempt(s) for {url}: {e}")
                return None, None, None
            except Exception as e:
                if norm_url:
                    self._failed_urls[norm_url] = f"{type(e).__name__}: {e}"
                logger.warning(f"Failed to fetch {url}: {e}")
                return None, None, None

        if html_content is None:
            return None, None, None

        return self.parse_html(html_content, url)

    def parse_html(self, html_content: str, url: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Extracts title, clean body text, and published date from HTML string."""
        if not html_content or len(html_content.strip()) == 0:
            return None, None, None

        title: Optional[str] = None
        published_date: Optional[str] = None
        raw_text: Optional[str] = None

        if trafilatura is not None:
            try:
                raw_text = trafilatura.extract(
                    html_content,
                    include_links=False,
                    include_images=False,
                    include_tables=True,
                    output_format="txt",
                    favor_precision=True
                )
                metadata = trafilatura.extract_metadata(html_content)
                if metadata:
                    if metadata.title:
                        title = metadata.title
                    if metadata.date:
                        published_date = str(metadata.date)
            except Exception as e:
                logger.debug(f"Trafilatura parsing exception: {e}")

        if not raw_text or len(raw_text.strip()) < 100 or not title:
            try:
                soup = BeautifulSoup(html_content, "html.parser")
                if not title and soup.title and soup.title.string:
                    title = soup.title.string.strip()

                if not raw_text or len(raw_text.strip()) < 100:
                    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                        tag.decompose()
                    body_text = soup.get_text(separator="\n", strip=True)
                    if len(body_text) > 100:
                        raw_text = body_text
            except Exception as e:
                logger.debug(f"BeautifulSoup fallback exception: {e}")

        if not title:
            parsed = urlparse(url)
            title = parsed.path.strip("/").split("/")[-1].replace("-", " ").replace("_", " ").title() or parsed.netloc

        if raw_text and len(raw_text.strip()) >= 50:
            return title, raw_text.strip(), published_date

        return None, None, None
