# SPDX-License-Identifier: Apache-2.0
"""Official pth loading, native model execution and FP32 state storage."""

import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from rwkv_native import FastRWKV7, State


def read_checkpoint(path):
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.pth"))
        if len(files) != 1:
            raise ValueError("Model directory must contain exactly one .pth checkpoint")
        path = files[0]
    if path.suffix != ".pth" or not path.is_file():
        raise ValueError("Expected a local official RWKV-7 .pth checkpoint")
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (
        not isinstance(weights, dict)
        or not weights
        or any(
            not isinstance(k, str)
            or not isinstance(v, torch.Tensor)
            or v.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            for k, v in weights.items()
        )
    ):
        raise ValueError("Expected a dense floating-point RWKV-7 state dict")
    validate_weights(weights)
    return weights


def validate_weights(weights):
    """Validate all shapes before allocating or mutating model storage."""
    try:
        vocab, width = weights["emb.weight"].shape
        heads, head_size = weights["blocks.0.att.r_k"].shape
        layers = {int(k.split(".")[1]) for k in weights if k.startswith("blocks.")}
        if width != heads * head_size or head_size != 64 or not layers:
            raise ValueError("RWKV-7 requires head size 64")
        if layers != set(range(max(layers) + 1)):
            raise ValueError("Checkpoint layers must be contiguous")
        shapes = {"emb.weight": (vocab, width), "head.weight": (vocab, width)}
        for root in ["ln_out", "blocks.0.ln0"] + [
            f"blocks.{i}.ln{j}" for i in layers for j in (1, 2)
        ]:
            shapes.update({root + suffix: (width,) for suffix in (".weight", ".bias")})
        for i in layers:
            root = f"blocks.{i}."
            for name in [*("x_" + x for x in "rwkvag"), "w0", "a0", "k_k", "k_a"]:
                shapes[root + "att." + name] = (1, 1, width)
            for name in ("receptance", "key", "value", "output"):
                shapes[root + "att." + name + ".weight"] = (width, width)
            shapes[root + "att.r_k"] = (heads, 64)
            for suffix in ("weight", "bias"):
                shapes[root + "att.ln_x." + suffix] = (width,)
            # Some official checkpoints retain unused layer-zero value mixing.
            branches = "wagv" if i or root + "att.v1" in weights else "wag"
            for branch in branches:
                prefix = root + "att." + branch
                rank = weights[prefix + "1"].shape[1]
                shapes[prefix + "1"] = (width, rank)
                shapes[prefix + "2"] = (rank, width)
                if branch == "v":
                    shapes[prefix + "0"] = (1, 1, width)
            intermediate = weights[root + "ffn.key.weight"].shape[0]
            shapes[root + "ffn.x_k"] = (1, 1, width)
            shapes[root + "ffn.key.weight"] = (intermediate, width)
            shapes[root + "ffn.value.weight"] = (width, intermediate)
        missing, extra = shapes.keys() - weights.keys(), weights.keys() - shapes.keys()
        if missing or extra:
            raise ValueError(
                f"Missing checkpoint weights: {sorted(missing)}; "
                f"unexpected: {sorted(extra)}"
            )
        for name, shape in shapes.items():
            if weights[name].shape != shape:
                raise ValueError(
                    f"Shape mismatch for {name}: {weights[name].shape} != {shape}"
                )
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(
            f"Incomplete or unsupported official RWKV-7 checkpoint: {exc}"
        ) from exc
    return SimpleNamespace(
        vocab_size=vocab,
        hidden_size=width,
        num_hidden_layers=len(layers),
        num_attention_heads=heads,
        head_size=64,
    )


def load_model(path, device, adapter_path=None, *, consistency="strict"):
    if adapter_path is not None:
        raise ValueError(
            "Native backend requires merged dense .pth weights; "
            "adapters are unsupported"
        )
    return RwkvForCausalLM(read_checkpoint(path), device, consistency=consistency)


@torch.no_grad()
def load_weights(model, path):
    weights = read_checkpoint(path)
    current = {
        name.replace("__", "."): value for name, value in model.native.weights.items()
    }
    if current.keys() != weights.keys() or any(
        current[name].shape != weights[name].shape for name in current
    ):
        raise ValueError("Reload changes model configuration or weight shapes")
    for name, target in current.items():
        target.copy_(weights[name])


class RwkvStateLayer:
    def __new__(cls, model, capacity):
        if hasattr(model, "devices"):
            from rwkv_native.pipeline import PipelineState

            return PipelineState(model, capacity)
        return super().__new__(cls)

    def __init__(self, model, capacity):
        self.capacity = capacity
        prototype = model.initial_state(1)
        head = model.weight("head.weight")
        shapes = [
            list(t.shape[1:])
            for group in (prototype.attention, prototype.channel, prototype.wkv)
            for t in group
        ]
        shapes += [[head.shape[0]], [head.shape[0]]]
        sizes = [math.prod(shape) for shape in shapes]
        self.storage = torch.zeros(
            (capacity, sum(sizes)), device=head.device, dtype=torch.float32
        )
        views = [
            part.view(capacity, *shape)
            for part, shape in zip(self.storage.split(sizes, dim=1), shapes)
        ]
        layers = len(prototype.attention)
        self.state = State(
            views[:layers], views[layers : 2 * layers], views[2 * layers : 3 * layers]
        )
        self.last_logits, self.last_penalty = views[-2:]

    def tensors(self):
        return (
            *self.state.attention,
            *self.state.channel,
            *self.state.wkv,
            self.last_logits,
            self.last_penalty,
        )

    def select(self, slots):
        return State(
            *[
                [value.index_select(0, slots) for value in group]
                for group in (self.state.attention, self.state.channel, self.state.wkv)
            ]
        )

    def update(self, slots, state):
        for target, value in zip(
            self.tensors(), (*state.attention, *state.channel, *state.wkv)
        ):
            target.index_copy_(0, slots, value)

    def reset_state_slots(self, slots):
        self.storage[slots] = 0

    def copy_state_slots(self, sources, targets):
        self.storage[targets] = self.storage[sources]

    def pack_slot(self, slot):
        return self.storage[slot].detach().to("cpu", copy=True)

    def restore_slot(self, slot, packed):
        self.storage[slot].copy_(packed)


class RwkvForCausalLM(nn.Module):
    def __init__(self, weights, device, *, consistency="strict"):
        super().__init__()
        self.config = validate_weights(weights)
        if isinstance(device, (list, tuple)):
            from rwkv_native.pipeline import PipelineRWKV7

            self.native = PipelineRWKV7(
                weights, devices=device, consistency=consistency
            )
        else:
            self.native = FastRWKV7(
                weights, device=device, precision="bf16", consistency=consistency
            )
        self.requires_grad_(False)
        self.eval()

    def forward(self, tokens, slots, state):
        if getattr(self.native, "use_graphs", False) and tokens.shape[1] == 1:
            return self.native.decode(tokens, slots, state)
        hidden, final = self.native.forward_features(tokens, state.select(slots))
        hidden = hidden[:, -1].contiguous()
        logits = self.compute_logits(hidden)
        state.update(slots, final)
        state.last_logits.index_copy_(0, slots, logits)
        return hidden

    def compute_logits(self, hidden):
        return self.native.project(
            hidden, self.native.weight("head.weight").T
        ).contiguous()
