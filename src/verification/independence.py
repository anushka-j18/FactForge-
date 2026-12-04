from __future__ import annotations
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
import torch
import torch.nn.functional as F

class SourceIndependenceFilter:
    """Filters duplicate or redundant sources using sentence embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.encoder = SentenceTransformer(model_name)

    def filter_independent_sources(self, sources_with_passages: List[Dict[str, Any]], threshold: float = 0.90) -> List[Dict[str, Any]]:
        if not sources_with_passages:
            return []
        passages = [item.get("passage", item.get("raw_text", "")) for item in sources_with_passages]

        valid_items = [(item, text) for item, text in zip(sources_with_passages, passages) if text.strip()]
        if not valid_items:
            return sources_with_passages

        sources, valid_passages = zip(*valid_items)
        sources = list(sources)

        embeddings = self.encoder.encode(list(valid_passages), convert_to_tensor=True)
        embeddings = F.normalize(embeddings, p=2, dim=1)

        independent_indices = [0]
        for i in range(1, len(embeddings)):
            sims = F.cosine_similarity(embeddings[i].unsqueeze(0), embeddings[torch.tensor(independent_indices)])
            if torch.all(sims < threshold):
                independent_indices.append(i)

        return [sources[i] for i in independent_indices]