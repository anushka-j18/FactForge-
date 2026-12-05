from __future__ import annotations
import hashlib
from typing import List, Dict, Any, Optional, Set
from sentence_transformers import SentenceTransformer
import torch
import torch.nn.functional as F


class SourceIndependenceFilter:
    """Filters duplicate sources and selects semantically relevant sources using sentence embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._embedding_cache: Dict[str, torch.Tensor] = {}
        try:
            self.encoder = SentenceTransformer(model_name)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load semantic similarity model '{model_name}': {exc}"
            ) from exc

    @staticmethod
    def _text_cache_key(text: str) -> str:
        normalized = " ".join((text or "").split()).lower()
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def _encode_texts(self, texts: List[str]) -> torch.Tensor:
        if not texts:
            return torch.empty((0, 0))
        missing_texts: List[str] = []
        missing_keys: List[str] = []
        keys = [self._text_cache_key(t) for t in texts]
        for key, text in zip(keys, texts):
            if key not in self._embedding_cache and key not in missing_keys:
                missing_keys.append(key)
                missing_texts.append(text)

        if missing_texts:
            encoded = self.encoder.encode(missing_texts, convert_to_tensor=True)
            encoded = F.normalize(encoded, p=2, dim=1)
            for idx, key in enumerate(missing_keys):
                self._embedding_cache[key] = encoded[idx].detach()

        return torch.stack([self._embedding_cache[key] for key in keys], dim=0)

    def filter_independent_sources(
        self,
        sources_with_passages: List[Dict[str, Any]],
        threshold: float = 0.90,
    ) -> List[Dict[str, Any]]:
        if not sources_with_passages:
            return []
        passages = [item.get("passage", item.get("raw_text", "")) for item in sources_with_passages]

        valid_items = [(item, text) for item, text in zip(sources_with_passages, passages) if text.strip()]
        if not valid_items:
            return sources_with_passages

        sources, valid_passages = zip(*valid_items)
        sources = list(sources)

        embeddings = self._encode_texts(list(valid_passages))

        independent_indices = [0]
        for i in range(1, len(embeddings)):
            sims = F.cosine_similarity(
                embeddings[i].unsqueeze(0),
                embeddings[torch.tensor(independent_indices)],
            )
            if torch.all(sims < threshold):
                independent_indices.append(i)

        return [sources[i] for i in independent_indices]

    @staticmethod
    def _chunk_text(
        text: str,
        *,
        max_chars: int = 8000,
        chunk_size: int = 1200,
        stride: int = 1000,
    ) -> List[str]:
        cleaned = (text or "").strip()[:max_chars]
        if not cleaned:
            return []
        if len(cleaned) <= chunk_size:
            return [cleaned]
        chunks: List[str] = []
        pos = 0
        while pos < len(cleaned):
            chunk = cleaned[pos : pos + chunk_size].strip()
            if chunk:
                chunks.append(chunk)
            if pos + chunk_size >= len(cleaned):
                break
            pos += stride
        return chunks

    def filter_relevant_sources_for_claim(
        self,
        claim_text: str,
        sources_with_passages: List[Dict[str, Any]],
        *,
        max_sources: Optional[int] = 4,
        min_similarity: float = 0.18,
        origin_source_id: Optional[str] = None,
        pinned_source_ids: Optional[Set[str]] = None,
        sub_question_id: Optional[str] = None,
        max_chars: int = 8000,
    ) -> List[Dict[str, Any]]:
        """Select semantically relevant sources via chunked similarity over bounded source text."""
        if not sources_with_passages:
            return []
        if not isinstance(claim_text, str) or not claim_text.strip():
            return list(sources_with_passages[:max_sources] if max_sources else sources_with_passages)

        all_chunks: List[str] = []
        chunk_owner_positions: List[int] = []
        valid_positions: Set[int] = set()

        for idx, item in enumerate(sources_with_passages):
            txt = str(item.get("passage", item.get("raw_text", "")) or "").strip()
            if not txt:
                continue
            src_chunks = self._chunk_text(txt, max_chars=max_chars)
            if src_chunks:
                valid_positions.add(idx)
                for chunk in src_chunks:
                    all_chunks.append(chunk)
                    chunk_owner_positions.append(idx)

        if not all_chunks:
            return list(sources_with_passages[:max_sources] if max_sources else sources_with_passages)

        claim_emb = self._encode_texts([claim_text])[0].unsqueeze(0)
        chunk_embs = self._encode_texts(all_chunks)
        chunk_sims = F.cosine_similarity(claim_emb, chunk_embs).tolist()

        sim_by_pos: Dict[int, float] = {}
        for pos, score in zip(chunk_owner_positions, chunk_sims):
            score_f = float(score)
            if pos not in sim_by_pos or score_f > sim_by_pos[pos]:
                sim_by_pos[pos] = score_f

        pinned_ids: Set[str] = set(pinned_source_ids or set())
        if origin_source_id:
            pinned_ids.add(origin_source_id)

        pinned_positions: List[int] = []
        ranked_candidates: List[tuple[int, float, int]] = []
        for idx, item in enumerate(sources_with_passages):
            sid = str(item.get("source_id", "")).strip()
            if sid and sid in pinned_ids:
                pinned_positions.append(idx)
                continue
            sim = sim_by_pos.get(idx, 0.0)
            same_sq = 1 if (sub_question_id and item.get("sub_question_id") == sub_question_id) else 0
            threshold = max(0.05, min_similarity * 0.5) if same_sq else min_similarity
            if sim >= threshold:
                ranked_candidates.append((same_sq, sim, idx))

        ranked_candidates.sort(key=lambda row: (row[0], row[1]), reverse=True)

        selected_positions: List[int] = list(pinned_positions)
        if max_sources is None:
            selected_positions.extend(row[2] for row in ranked_candidates)
        else:
            effective_cap = max(max_sources, len(pinned_positions))
            remaining_slots = max(0, effective_cap - len(selected_positions))
            selected_positions.extend(row[2] for row in ranked_candidates[:remaining_slots])

        # Ensure at least 1 source if pool is non-empty and nothing passed threshold
        if not selected_positions and valid_positions:
            best_pos = max(valid_positions, key=lambda pos: sim_by_pos.get(pos, 0.0))
            selected_positions.append(best_pos)

        selected_set = set(selected_positions)
        return [
            item
            for idx, item in enumerate(sources_with_passages)
            if idx in selected_set
        ]
