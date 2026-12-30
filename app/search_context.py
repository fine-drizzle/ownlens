"""Reuse small derived inputs within one search, never across requests."""
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

_inputs: ContextVar[dict | None] = ContextVar("search_inputs", default=None)
_MAX_TEXT_VECTORS = 128


@contextmanager
def reuse_inputs():
    """Nested photo/video/library searches share inputs until the caller returns."""
    if _inputs.get() is not None:
        yield
        return
    token = _inputs.set({"text": OrderedDict(), "gates": {}})
    try:
        yield
    finally:
        _inputs.reset(token)


def embed_text(model_key: str, text: str) -> np.ndarray:
    from . import models

    inputs = _inputs.get()
    if inputs is None:
        return models.embed_text(model_key, text)
    cache = inputs["text"]
    key = (model_key, text)
    if key not in cache:
        cache[key] = np.array(models.embed_text(model_key, text), copy=True)
        if len(cache) > _MAX_TEXT_VECTORS:
            cache.popitem(last=False)
    cache.move_to_end(key)
    # Callers may modify an embedding without changing a later branch's input.
    return cache[key].copy()


def gate_info(tag_id: int) -> dict:
    from . import classifiers

    inputs = _inputs.get()
    if inputs is None:
        return classifiers.gate_info(tag_id)
    cache = inputs["gates"]
    if tag_id not in cache:
        cache[tag_id] = classifiers.gate_info(tag_id)
    return cache[tag_id]
