"""High-quality, fail-soft HTML scraping and article text extraction using Trafilatura."""

from __future__ import annotations
import logging
from typing import Optional, Tuple
from urllib.parse import urlparse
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

    def __init__(self, timeout: float = 10.0):
        self.timeout = timeout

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
        """Synchronously downloads and extracts content from a URL."""
        try:
            with httpx.Client(
                headers=DEFAULT_HEADERS,
                timeout=self.timeout,
                follow_redirects=True,
                verify=False
            ) as client:
                response = client.get(url)
                if response.status_code >= 400:
                    logger.warning(f"HTTP {response.status_code} for URL: {url}")
                    return None, None, None
                html_content = response.text
        except Exception as e:
            logger.warning(f"Failed to fetch {url}: {e}")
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
