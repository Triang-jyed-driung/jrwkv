# SPDX-License-Identifier: Apache-2.0
"""Two-device inference must preserve strict single-device state and cache behavior."""

import pytest
import torch

from jrwkv.cache import BlockPool
from jrwkv.model import RwkvForCausalLM, RwkvStateLayer, load_weights
from tests.test_model import tiny_weights

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="requires two available CUDA devices"
)


@torch.inference_mode()
def test_pipeline_prefill_decode_cache_reload(tmp_path, tokenizer):
    weights = tiny_weights()
    reference = RwkvForCausalLM(weights, "cuda:1")
    model = RwkvForCausalLM(weights, ["cuda:0", "cuda:1"])
    native = model.native
    native.chunk_size = 2
    try:
        torch.cuda.set_device(1)
        actual, expected = (
            RwkvStateLayer(native, 5),
            RwkvStateLayer(reference.native, 5),
        )
        for micro, batch, length in [
            (1, 4, 5),
            (1, 1, 1),
            (1, 2, 1),
            (1, 4, 1),
            (2, 4, 1),
            (4, 4, 1),
            (1, 2, 3),
        ]:
            native.microbatch_size = micro
            slots = torch.tensor([4, 1, 3, 0][:batch], device="cuda:1")
            tokens = torch.randint(0, 128, (batch, length), device="cuda:1")
            model(tokens, slots, actual)
            reference(tokens, slots, expected)
            torch.testing.assert_close(
                actual.last_logits, expected.last_logits, atol=0, rtol=0
            )
            for name in ("attention", "channel", "wkv"):
                for a, b in zip(
                    getattr(actual.state, name), getattr(expected.state, name)
                ):
                    torch.testing.assert_close(a.cpu(), b.cpu(), atol=0, rtol=0)
        actual.last_penalty[4].fill_(3)
        pool = BlockPool(tmp_path / "cache", 2, tokenizer)
        saved = actual.pack_slot(4)
        pool.store([98, 99], 4, actual)
        actual.reset_state_slots([4])
        _, path = pool.match([98, 99, 100])
        pool.restore(path, 4, actual)
        torch.testing.assert_close(actual.pack_slot(4), saved, atol=0, rtol=0)
        actual.copy_state_slots([4], [2])
        torch.testing.assert_close(actual.pack_slot(2), saved, atol=0, rtol=0)
        path = tmp_path / "weights.pth"
        torch.save(weights, path)
        load_weights(model, path)
        assert set(native.weights) == set(reference.native.weights)
    finally:
        native.close()
