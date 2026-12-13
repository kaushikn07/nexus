"""Local embeddings: all-MiniLM-L6-v2 exported to ONNX.

Why local: 384-dim MiniLM on CPU is ~5ms/chunk and costs nothing per query, which is what
makes "embed once, never per query" and the semantic cache affordable. Torch is not needed;
onnxruntime + tokenizers is ~90MB of weights instead of ~2GB of runtime.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

log = logging.getLogger(__name__)

MODEL_REPO = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_DIR = os.environ.get("NEXUS_ONNX_DIR", "/models/minilm")


def _l2(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return v / n


class Embedder:
    def __init__(self, model_dir: str = DEFAULT_DIR, dim: int = 384, cache=None,
                 allow_fallback: bool = False):
        self.model_dir = Path(model_dir)
        self.dim = dim
        self.cache = cache
        self.allow_fallback = allow_fallback
        self.session = None
        self.tokenizer = None
        self.backend = "uninitialised"
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def load(self) -> None:
        if self.backend != "uninitialised":
            return
        with self._lock:
            if self.backend != "uninitialised":
                return
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer

                model_path = self.model_dir / "model.onnx"
                tok_path = self.model_dir / "tokenizer.json"
                if not model_path.exists():
                    raise FileNotFoundError(f"{model_path} missing")
                so = ort.SessionOptions()
                so.intra_op_num_threads = 1
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.session = ort.InferenceSession(str(model_path), sess_options=so,
                                                    providers=["CPUExecutionProvider"])
                self.tokenizer = Tokenizer.from_file(str(tok_path))
                self.tokenizer.enable_truncation(max_length=256)
                self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
                self.backend = "onnx-minilm"
                log.info("embedder ready: %s", self.backend)
            except Exception as exc:  # noqa: BLE001
                if not self.allow_fallback:
                    self.backend = "unavailable"
                    log.warning("embedder unavailable: %s", exc)
                    return
                self.backend = "hash-fallback"
                log.warning("embedder fallback (deterministic hashing): %s", exc)

    @property
    def ready(self) -> bool:
        return self.backend in ("onnx-minilm", "hash-fallback")

    # ------------------------------------------------------------------
    def _hash_embed(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in (text or "").lower().split():
            hv = int(hashlib.md5(tok.encode()).hexdigest()[:8], 16)
            v[hv % self.dim] += 1.0
        return _l2(v.reshape(1, -1))[0]

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        encs = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        names = {i.name for i in self.session.get_inputs()}
        if "token_type_ids" in names:
            feed["token_type_ids"] = np.zeros_like(ids)
        out = self.session.run(None, feed)[0]           # (B, T, 384)
        m = mask[..., None].astype(np.float32)
        pooled = (out * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-6, None)
        return _l2(pooled.astype(np.float32))

    # ------------------------------------------------------------------
    def embed(self, texts: Iterable[str], use_cache: bool = True) -> list[list[float]]:
        texts = [t if t else " " for t in texts]
        if not texts:
            return []
        self.load()
        out: list[Optional[list[float]]] = [None] * len(texts)
        if use_cache and self.cache and self.cache.enabled:
            for i, t in enumerate(texts):
                hit = self.cache.get_embedding_sync(t) if hasattr(self.cache, "get_embedding_sync") else None
                if hit:
                    out[i] = hit
        todo = [i for i, v in enumerate(out) if v is None]
        if todo:
            if self.backend == "onnx-minilm":
                for start in range(0, len(todo), 32):
                    batch_idx = todo[start:start + 32]
                    vecs = self._encode_batch([texts[i] for i in batch_idx])
                    for i, v in zip(batch_idx, vecs):
                        out[i] = v.tolist()
            elif self.backend == "hash-fallback":
                for i in todo:
                    out[i] = self._hash_embed(texts[i]).tolist()
            else:
                raise RuntimeError("embedder not loaded")
        return [v for v in out]  # type: ignore[list-item]

    async def aembed(self, texts: list[str], use_cache: bool = True) -> list[list[float]]:
        """Async wrapper with the Redis embedding cache in front."""
        if not texts:
            return []
        self.load()
        results: list[Optional[list[float]]] = [None] * len(texts)
        if use_cache and self.cache and self.cache.enabled:
            for i, t in enumerate(texts):
                hit = await self.cache.get_embedding(t)
                if hit:
                    results[i] = hit
        missing = [i for i, v in enumerate(results) if v is None]
        if missing:
            import asyncio
            loop = asyncio.get_running_loop()
            vecs = await loop.run_in_executor(None, self.embed, [texts[i] for i in missing], False)
            for i, v in zip(missing, vecs):
                results[i] = v
                if use_cache and self.cache and self.cache.enabled:
                    await self.cache.put_embedding(texts[i], v)
        return [v for v in results]  # type: ignore[list-item]

    async def embed_one(self, text: str) -> list[float]:
        return (await self.aembed([text]))[0]

    def info(self) -> dict:
        return {"backend": self.backend, "dim": self.dim, "model": MODEL_REPO,
                "model_dir": str(self.model_dir)}
