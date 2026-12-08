"""FactForge Research & Source Retrieval Agent (Member 1 - Jhalak Verma)."""

from .schemas import Source, Claim, SubQuestion, ResearchAgentOutput
from .search_engine import DuckDuckGoSearcher, search_sources
from .scraper import ContentScraper
from .query_decomposer import QueryDecomposer, decompose_question
from .claim_extractor import ClaimExtractor, extract_claims
from .re_research_handler import ReResearchHandler
from .agent import ResearchAgent
from .llm.base import BaseLLMClient
from .llm.local_ollama import OllamaClient
from .llm.mock_llm import MockLLMClient

__all__ = [
    "Source",
    "Claim",
    "SubQuestion",
    "ResearchAgentOutput",
    "DuckDuckGoSearcher",
    "search_sources",
    "ContentScraper",
    "QueryDecomposer",
    "decompose_question",
    "ClaimExtractor",
    "extract_claims",
    "ReResearchHandler",
    "ResearchAgent",
    "BaseLLMClient",
    "OllamaClient",
    "MockLLMClient",
]
