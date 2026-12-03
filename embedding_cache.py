"""Text-indexed embedding caches shared by training and inference."""

import hashlib
import os
import tempfile
from pathlib import Path

import torch


def encoder_metadata(encoder, max_length):
    identity = getattr(encoder, "_cache_identity", None)
    if identity is None:
        model_name = str(encoder.model_name)
        local_path = Path(model_name).expanduser()
        config = getattr(getattr(encoder, "model", None), "config", None)
        revision = getattr(config, "_commit_hash", None)
        if local_path.is_dir():
            # Content fingerprints remain valid when a local model is relocated.
            digest = hashlib.sha256()
            for path in sorted(local_path.iterdir()):
                if path.is_file() and path.suffix in {".json", ".txt", ".bin", ".safetensors", ".model"}:
                    digest.update(path.name.encode("utf-8") + b"\0")
                    with path.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                            digest.update(chunk)
            model_name = "local:" + digest.hexdigest()
            revision = None
        identity = {"model_name": model_name, "revision": revision}
        encoder._cache_identity = identity
    return {
        "version": 1,
        **identity,
        "dimension": int(encoder.dim),
        "pooling": "attention_masked_mean",
        "normalize": bool(encoder.normalize),
        "max_length": int(max_length),
    }


def atomic_torch_save(payload, path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    os.close(handle)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _text_bank(texts, embeddings, dimension):
    if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
        raise ValueError("Embedding cache has invalid text keys")
    if not isinstance(embeddings, torch.Tensor) or embeddings.shape != (len(texts), dimension):
        raise ValueError("Embedding cache shape does not match its text keys or encoder")
    if not torch.isfinite(embeddings).all():
        raise ValueError("Embedding cache contains non-finite values")
    bank = {}
    for text, vector in zip(texts, embeddings.float()):
        if text in bank and not torch.equal(bank[text], vector):
            raise ValueError("Embedding cache has conflicting vectors for the same text")
        bank[text] = vector
    return bank


def _encode_missing(encoder, texts, bank, max_length, batch_size):
    missing = list(dict.fromkeys(text for text in texts if text not in bank))
    if missing:
        vectors = encoder.encode_texts(missing, max_length=max_length, batch_size=batch_size)
        bank.update(_text_bank(missing, vectors.detach().cpu(), int(encoder.dim)))
    if not texts:
        return torch.empty((0, int(encoder.dim)), dtype=torch.float32)
    return torch.stack([bank[text] for text in texts])


@torch.no_grad()
def load_or_compute_embeddings(
    encoder, role_texts, question_texts, cache_path, max_length, batch_size, update_cache=True
):
    """Return vectors aligned to the supplied text lists, rebuilding stale caches.

    Old cache files remain readable. Their vectors are recomputed once because
    they do not identify the encoder and tokenization settings that produced them.
    """
    role_texts = list(role_texts)
    question_texts = list(question_texts)
    metadata = encoder_metadata(encoder, max_length)
    role_bank, question_bank = {}, {}
    cache_exists = bool(cache_path) and os.path.exists(cache_path)
    if cache_exists:
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if not isinstance(cached, dict):
            raise ValueError("Embedding cache must contain a dictionary")
        if cached.get("encoder_metadata") == metadata:
            role_bank = _text_bank(
                cached.get("roles", cached.get("role_texts")), cached.get("role_emb"), encoder.dim
            )
            question_bank = _text_bank(
                cached.get("questions", cached.get("q_texts")), cached.get("q_emb"), encoder.dim
            )
        else:
            print(f"[Cache] rebuilding {cache_path}: encoder metadata differs or is absent")

    role_emb = _encode_missing(encoder, role_texts, role_bank, max_length, batch_size)
    q_emb = _encode_missing(encoder, question_texts, question_bank, max_length, batch_size)
    if cache_path and (update_cache or not cache_exists):
        stored_roles = list(role_bank)
        stored_questions = list(question_bank)
        atomic_torch_save({
            "roles": stored_roles,
            "questions": stored_questions,
            "role_emb": _encode_missing(encoder, stored_roles, role_bank, max_length, batch_size),
            "q_emb": _encode_missing(encoder, stored_questions, question_bank, max_length, batch_size),
            "encoder_metadata": metadata,
        }, cache_path)
    return role_texts, question_texts, role_emb, q_emb
