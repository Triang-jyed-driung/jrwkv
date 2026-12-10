# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from jrwkv.tokenizers.rwkv import RwkvTokenizer


@pytest.fixture
def tokenizer(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"eos_token_id": 0}))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {"chat_template": "{% for m in messages %}{{ m.content }} {% endfor %}"}
        )
    )
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"temperature": 0.7, "penalty_decay": 0.9})
    )
    (tmp_path / "fake_think_generation_config.json").write_text(
        json.dumps({"temperature": 0.2})
    )
    return RwkvTokenizer(tmp_path)


class DeterministicRunner:
    """CPU execution contract for scheduler/transport tests, not model validation."""

    def __init__(self, model, **kwargs):
        self.slots = {}
        self.steps = []

    def add_requests(self, requests):
        for request in requests:
            self.slots[request.slot] = request.request_id

    def execute_model(self, batch):
        assert all(self.slots[r.slot] == r.request_id for r in batch.requests)
        self.steps.append(tuple(r.request_id for r in batch.requests))
        return [99 for _ in batch.sample_indices]


@pytest.fixture
def runner_factory():
    return DeterministicRunner


@pytest.fixture(autouse=True)
def event_loop_wakeup(monkeypatch):
    """Timers keep CPU tests progressing where the sandbox denies self-pipe sends."""
    import asyncio
    import socket

    left, right = socket.socketpair()
    try:
        left.send(b"x")
        return
    except PermissionError:
        pass
    finally:
        left.close()
        right.close()
    original = asyncio.run

    def run(coroutine, **kwargs):
        def loop_factory():
            loop = asyncio.new_event_loop()

            def tick():
                loop.call_later(0.001, tick)

            tick()
            return loop

        return original(coroutine, loop_factory=loop_factory, **kwargs)

    monkeypatch.setattr(asyncio, "run", run)


@pytest.fixture
def cache_state():
    from types import SimpleNamespace

    import torch

    storage = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    return SimpleNamespace(
        storage=storage,
        tensors=lambda: (storage[:, :2], storage[:, 2:]),
        pack_slot=lambda slot: storage[slot].clone(),
        restore_slot=lambda slot, packed: storage[slot].copy_(packed),
    )
