"""Frozen text encoder for log node representations (Section 3.3)."""

from __future__ import annotations

import hashlib
from typing import Dict, List
import numpy as np


class FrozenTextEncoder:
    """Produces fixed-dimensional frozen embeddings for Drain log templates.

    Supports:
    - HuggingFace Transformer models (e.g. `BAAI/bge-small-en-v1.5`) with frozen parameters.
    - Deterministic `hash_<dim>` n-gram projection encoder for fast offline / smoke runs.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", embedding_dim: int = 384, device: str = "cpu") -> None:
        self.model_name = model_name
        self.embedding_dim = embedding_dim
        self.device = device
        self._cache: Dict[str, np.ndarray] = {}
        self._hf_model = None
        self._hf_tokenizer = None

        if not model_name.startswith("hash_"):
            from transformers import AutoModel, AutoTokenizer
            import torch

            self._hf_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._hf_model = AutoModel.from_pretrained(model_name)
            self._hf_model.eval()
            for p in self._hf_model.parameters():
                p.requires_grad = False
            self._hf_model.to(device)
            hidden_sz = getattr(self._hf_model.config, "hidden_size", embedding_dim)
            self.embedding_dim = int(hidden_sz)

    def _encode_hash(self, text: str) -> np.ndarray:
        vec = np.zeros(self.embedding_dim, dtype=np.float32)
        words = text.lower().split()
        ngrams = list(words) + [f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1)]
        if not ngrams:
            ngrams = ["<empty>"]
        for ng in ngrams:
            digest = hashlib.blake2b(ng.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            idx = h % self.embedding_dim
            sign = 1.0 if ((h >> 32) & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec

    def encode_batch(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        missing = [t for t in set(texts) if t not in self._cache]
        if missing:
            if self._hf_model is None:
                for t in missing:
                    self._cache[t] = self._encode_hash(t)
            else:
                import torch

                with torch.no_grad():
                    enc = self._hf_tokenizer(
                        missing,
                        padding=True,
                        truncation=True,
                        max_length=128,
                        return_tensors="pt",
                    ).to(self.device)
                    out = self._hf_model(**enc)
                    # Mean pooling with attention mask
                    mask = enc["attention_mask"].unsqueeze(-1).float()
                    pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
                    arr = pooled.cpu().numpy().astype(np.float32)
                    for t, row in zip(missing, arr):
                        self._cache[t] = row

        return np.stack([self._cache[t] for t in texts], axis=0)
