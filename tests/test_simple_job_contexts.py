"""Context migration coverage for the small classification/indexing jobs.

These tests use the real lifecycle runner and its worker threads.  Model
operations are patched at their narrow seams so the tests exercise handler
checkpoint placement and runner state transitions without downloading a
checkpoint.
"""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from app import artifacts, auto_organize, classifiers, collection_recommender, collections
from app import jobs
from app import models, search
from conftest import make_image, make_tag, unit_vec
from tests.job_context_helpers import (
    job_state as _state,
    make_runner,
    stop_runner as _stop,
    wait_until as _wait_until,
)


CONTEXT_KINDS = {
    "collection_retrain",
    "retrain",
    "retrain_all_gates",
    "rescore_all",
    "switch_primary",
    "auto_organize_scan",
}


def _runner(db, kind, handler):
    return make_runner(db, kind, handler, lane="simple")


def test_context_handlers_are_registered_before_runner_start():
    jobs.bootstrap_handlers()
    specs = jobs._registry.snapshot()
    assert CONTEXT_KINDS <= set(specs)
    assert {kind for kind in CONTEXT_KINDS if specs[kind].style == "context"} == CONTEXT_KINDS


def test_rescore_context_separates_user_cancel_and_shutdown(app_db, monkeypatch):
    make_tag(app_db, "cancel-or-shutdown-one")
    make_tag(app_db, "cancel-or-shutdown-two")
    started = threading.Event()
    release = threading.Event()
    calls = {"count": 0}

    def fake_rescore(_tag_id):
        calls["count"] += 1
        if calls["count"] == 1:
            started.set()
            assert release.wait(3)

    monkeypatch.setattr(classifiers, "rescore", fake_rescore)
    runner = _runner(app_db, "rescore_all", classifiers.run_rescore_all_job)
    job_id = runner.enqueue("rescore_all")
    runner.start()
    assert started.wait(3)
    assert runner.cancel(job_id)
    release.set()
    assert _wait_until(lambda: _state(app_db, job_id) == "cancelled")
    _stop(runner)


def test_rescore_context_shutdown_requeues_with_typed_checkpoint(app_db, monkeypatch):
    make_tag(app_db, "shutdown-one")
    make_tag(app_db, "shutdown-two")
    started = threading.Event()
    release = threading.Event()
    calls = {"count": 0}

    def fake_rescore(_tag_id):
        calls["count"] += 1
        if calls["count"] == 1:
            started.set()
            assert release.wait(3)

    monkeypatch.setattr(classifiers, "rescore", fake_rescore)
    runner = _runner(app_db, "rescore_all", classifiers.run_rescore_all_job)
    job_id = runner.enqueue("rescore_all")
    runner.start()
    assert started.wait(3)
    runner.request_stop("shutdown")
    release.set()
    assert _wait_until(lambda: _state(app_db, job_id) == "queued")
    assert runner.join(3)


def test_collection_context_passes_lifecycle_context_to_training_helper(
        app_db, monkeypatch):
    collection_id = collections.create_collection("context collection")
    seen = []

    def fake_train(changed_id, progress_cb, *, context):
        seen.append((changed_id, context.job_id))
        context.checkpoint()
        progress_cb({"phase": "fake"})
        return {"ok": True}

    monkeypatch.setattr(collection_recommender, "train_collection", fake_train)
    runner = _runner(
        app_db, "collection_retrain",
        collection_recommender.run_collection_retrain_job)
    job_id = runner.enqueue("collection_retrain", {"collection_id": collection_id})
    runner.start()
    assert _wait_until(lambda: _state(app_db, job_id) == "done")
    _stop(runner)
    assert seen == [(collection_id, job_id)]


def test_auto_organize_context_reports_normal_completion(app_db):
    runner = _runner(
        app_db, "auto_organize_scan", auto_organize.run_auto_organize_scan_job)
    job_id = runner.enqueue("auto_organize_scan")
    runner.start()
    assert _wait_until(lambda: _state(app_db, job_id) == "done")
    _stop(runner)


@pytest.mark.parametrize("mode, expected_state", [
    ("cancel", "cancelled"),
    ("shutdown", "queued"),
])
def test_switch_invalidates_collections_before_interruptible_retrain(
        app_db, monkeypatch, mode, expected_state):
    order = []
    retrain_started = threading.Event()
    release = threading.Event()

    monkeypatch.setattr(models, "set_primary_model",
                        lambda _key: order.append("set-primary"))
    monkeypatch.setattr(search, "invalidate_embedding_cache",
                        lambda: order.append("invalidate-search"))
    monkeypatch.setattr(classifiers, "mark_gates_stale",
                        lambda _reason: order.append("invalidate-gates"))

    def mark_collections_stale():
        order.append("invalidate-collections")
        return []

    monkeypatch.setattr(collection_recommender, "mark_all_stale",
                        mark_collections_stale)

    def fake_retrain(*, progress_cb, context):
        order.append("retrain")
        retrain_started.set()
        assert release.wait(3)
        context.checkpoint()

    monkeypatch.setattr(classifiers, "retrain_all_semantic_tags", fake_retrain)
    runner = _runner(app_db, "switch_primary", classifiers.run_switch_primary_job)
    job_id = runner.enqueue("switch_primary", {"model": "SigLIP2-B16"})
    runner.start()
    assert retrain_started.wait(3)
    assert order[:4] == [
        "set-primary", "invalidate-search", "invalidate-gates",
        "invalidate-collections",
    ]
    if mode == "cancel":
        assert runner.cancel(job_id)
    else:
        runner.request_stop("shutdown")
    release.set()
    assert _wait_until(lambda: _state(app_db, job_id) == expected_state)
    if mode == "cancel":
        _stop(runner)
    else:
        assert runner.join(3)
