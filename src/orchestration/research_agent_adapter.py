from __future__ import annotations

import inspect
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit, urlunsplit

import httpx

from src.research_agent.agent import ResearchAgent
from src.research_agent.schemas import Claim

from .schemas import ResearchProviderInput, ResearchProviderOutput


class ResearchAgentProvider:
    """
    Adapter bridging Track 1's ResearchAgent to Track 3's ResearchProvider protocol.

    Delegates tie-breaker / hallucination-recovery search to ResearchAgent.re_research_output(),
    reconstructs Claim context when stateless, filters duplicate URLs (ignoring trailing
    slashes and URL fragments), and remaps colliding source IDs while preserving metadata.
    """

    def __init__(
        self,
        research_agent: Optional[ResearchAgent] = None,
        name: str = "research_agent_provider",
    ) -> None:
        self.agent = research_agent if research_agent is not None else ResearchAgent()
        self.name = name

    @staticmethod
    def normalize_url(url: str) -> str:
        stripped = url.strip()
        if not stripped:
            return ""
        try:
            parts = urlsplit(stripped)
        except ValueError:
            return stripped.split("#", 1)[0].rstrip("/").casefold()

        if not parts.scheme and not parts.netloc:
            return stripped.split("#", 1)[0].rstrip("/").casefold()

        path = parts.path.rstrip("/")
        return urlunsplit(
            (
                parts.scheme.casefold(),
                parts.netloc.casefold(),
                path,
                parts.query,
                "",
            )
        )

    def _resolve_claim_for_retry(self, request: ResearchProviderInput) -> Optional[Claim]:
        registry = getattr(self.agent.re_research_handler, "claim_registry", {})
        if request.claim_id in registry:
            return None

        origin_source_id = (
            request.supporting_sources[0]
            if request.supporting_sources
            else (
                request.existing_source_ids[0]
                if request.existing_source_ids
                else "SRC-INITIAL"
            )
        )
        return Claim(
            claim_id=request.claim_id,
            sub_question_id=request.sub_question_id,
            source_id=origin_source_id,
            claim_text=request.claim_text,
            exact_quote=request.claim_text,
        )

    @staticmethod
    def _next_non_colliding_source_id(
        attempt_number: int,
        used_ids: set[str],
        counter: int,
    ) -> tuple[str, int]:
        idx = counter
        while True:
            candidate = f"SRC-R{attempt_number}-{idx:03d}"
            idx += 1
            if candidate not in used_ids:
                return candidate, idx

    def fetch_tie_breaker(
        self, request: ResearchProviderInput
    ) -> ResearchProviderOutput:
        claim_arg = self._resolve_claim_for_retry(request)
        sub_question_arg = request.question_text.strip() or None

        try:
            call_kwargs: Dict[str, Any] = {
                "claim_id": request.claim_id,
                "reason": request.reason.value,  # type: ignore[arg-type]
                "claim": claim_arg,
                "sub_question": sub_question_arg,
                "original_query": request.original_query,
            }
            try:
                sig = inspect.signature(self.agent.re_research_output)
                if "exclude_urls" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    call_kwargs["exclude_urls"] = list(request.existing_urls)
            except (TypeError, ValueError):
                pass
            agent_output = self.agent.re_research_output(**call_kwargs)
        except (httpx.HTTPError, OSError, TimeoutError, ConnectionError, RuntimeError) as exc:
            return ResearchProviderOutput(
                sources=[],
                extracted_claims=[],
                provider_name=self.name,
                notes=f"Research retrieval failed ({type(exc).__name__}): {exc}",
            )

        existing_url_set = {
            self.normalize_url(u)
            for u in request.existing_urls
            if isinstance(u, str) and u.strip()
        }
        used_source_ids = {
            sid.strip()
            for sid in request.existing_source_ids
            if isinstance(sid, str) and sid.strip()
        }

        filtered_sources: List[Dict[str, Any]] = []
        remapped_ids: Dict[str, str] = {}
        accepted_original_ids: set[str] = set()
        duplicate_url_count = int(agent_output.metadata.get("duplicate_urls_filtered", 0) or 0)
        remapped_count = 0
        remap_counter = 1

        for src in agent_output.sources:
            src_dict = src.model_dump(mode="json")
            norm_url = self.normalize_url(str(src_dict.get("url", "")))
            if norm_url and norm_url in existing_url_set:
                duplicate_url_count += 1
                continue

            if norm_url:
                existing_url_set.add(norm_url)

            original_sid = str(src_dict.get("source_id", "")).strip()
            accepted_original_ids.add(original_sid)
            if not original_sid or original_sid in used_source_ids:
                new_sid, remap_counter = self._next_non_colliding_source_id(
                    attempt_number=request.attempt_number,
                    used_ids=used_source_ids,
                    counter=remap_counter,
                )
                if original_sid:
                    remapped_ids[original_sid] = new_sid
                src_dict["source_id"] = new_sid
                remapped_count += 1
            else:
                src_dict["source_id"] = original_sid

            used_source_ids.add(src_dict["source_id"])
            filtered_sources.append(src_dict)

        filtered_claims: List[Dict[str, Any]] = []
        for clm in agent_output.extracted_claims:
            clm_dict = clm.model_dump(mode="json")
            clm_sid = str(clm_dict.get("source_id", "")).strip()
            if clm_sid not in accepted_original_ids:
                continue
            if clm_sid in remapped_ids:
                clm_dict["source_id"] = remapped_ids[clm_sid]
            filtered_claims.append(clm_dict)

        cap_reached = bool(agent_output.metadata.get("retry_cap_reached"))
        if cap_reached:
            note = (
                f"ResearchAgent internal retry cap reached for claim '{request.claim_id}'; "
                "no additional sources retrieved."
            )
        elif not filtered_sources and duplicate_url_count > 0:
            note = (
                f"All {duplicate_url_count} retrieved source(s) matched existing URLs "
                "and were filtered as duplicates."
            )
        elif not agent_output.sources:
            note = f"No new sources were found for claim '{request.claim_id}'."
        else:
            note = (
                f"Retrieved {len(filtered_sources)} new source(s) "
                f"(filtered {duplicate_url_count} duplicate URL(s), "
                f"remapped {remapped_count} colliding source ID(s))."
            )

        return ResearchProviderOutput(
            sources=filtered_sources,
            extracted_claims=filtered_claims,
            provider_name=self.name,
            notes=note,
        )
