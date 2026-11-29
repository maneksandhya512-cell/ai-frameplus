"""OpenCLIP image/text embeddings with an on-disk cache (Feature 4 and 5).

CLIP maps images and text into the SAME vector space, so the cosine similarity
between a query's vector and a frame's vector says how well the frame matches the
words. Vectors are L2-normalised, so cosine similarity = dot product.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np

from framepulse import config
from framepulse.models import FrameRecord

Progress = Callable[[str, int, int], None]


class ClipEmbedder:
    def __init__(self, model_name: str | None = None, pretrained: str | None = None,
                 batch_size: int = 16):
        import open_clip
        import torch

        self.torch = torch
        self.batch_size = batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        name = model_name or config.CLIP_MODEL
        pre = pretrained or config.CLIP_PRETRAINED
        # FRAMEPULSE_CLIP_PRETRAINED=none gives random weights: only for offline plumbing tests.
        pre_arg = None if str(pre).lower() in ("", "none") else pre
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(name, pretrained=pre_arg)
        self.model.eval().to(self.device)
        self.tokenizer = open_clip.get_tokenizer(name)
        self.name = f"{name}/{pre}"

    def embed_images(self, paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
        """Returns (vectors [N, D], ok_mask [N]). Unreadable images get zero vectors."""
        from PIL import Image

        dim = self.model.visual.output_dim
        out = np.zeros((len(paths), dim), dtype=np.float32)
        ok = np.zeros(len(paths), dtype=bool)
        for start in range(0, len(paths), self.batch_size):
            batch_idx, tensors = [], []
            for i in range(start, min(start + self.batch_size, len(paths))):
                try:
                    with Image.open(paths[i]) as im:
                        tensors.append(self.preprocess(im.convert("RGB")))
                    batch_idx.append(i)
                except Exception:
                    continue
            if not tensors:
                continue
            with self.torch.no_grad():
                feats = self.model.encode_image(self.torch.stack(tensors).to(self.device))
                feats = feats / feats.norm(dim=-1, keepdim=True)
            out[batch_idx] = feats.cpu().numpy().astype(np.float32)
            ok[batch_idx] = True
        return out, ok

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        with self.torch.no_grad():
            tokens = self.tokenizer(texts).to(self.device)
            feats = self.model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)


@lru_cache(maxsize=1)
def get_embedder() -> ClipEmbedder:
    return ClipEmbedder()


# ------------------------------------------------------------------ cache
def load_embedding_cache(video_dir: Path, model_tag: str) -> dict[str, np.ndarray]:
    path = video_dir / "embeddings.npz"
    if not path.exists():
        return {}
    try:
        data = np.load(path, allow_pickle=False)
        if str(data["model"]) != model_tag:  # different model => vectors not comparable
            return {}
        return {n: v for n, v in zip(data["names"].tolist(), data["vecs"])}
    except Exception:
        return {}


def _save_cache(video_dir: Path, model_tag: str, cache: dict[str, np.ndarray]) -> None:
    names = np.array(list(cache.keys()))
    vecs = np.stack(list(cache.values())) if cache else np.zeros((0, 1), dtype=np.float32)
    tmp = video_dir / "embeddings.tmp.npz"
    np.savez(tmp, names=names, vecs=vecs, model=np.array(model_tag))
    os.replace(tmp, video_dir / "embeddings.npz")


def run_embeddings(
    records: list[FrameRecord],
    video_dir: Path,
    embedder: ClipEmbedder | None = None,
    progress: Progress | None = None,
    chunk: int = 64,
) -> dict[str, np.ndarray]:
    """Embed every record not in the cache. Returns filename -> unit vector."""
    emb = embedder or get_embedder()
    cache = load_embedding_cache(video_dir, emb.name)
    todo = [r for r in records if r.filename not in cache]
    for start in range(0, len(todo), chunk):
        part = todo[start:start + chunk]
        vecs, ok = emb.embed_images([video_dir / r.frame_path for r in part])
        for r, v, good in zip(part, vecs, ok):
            if good:
                cache[r.filename] = v
        if progress:
            progress("embed", min(start + chunk, len(todo)), len(todo))
        _save_cache(video_dir, emb.name, cache)  # checkpoint: resume after interruption
    return {r.filename: cache[r.filename] for r in records if r.filename in cache}
