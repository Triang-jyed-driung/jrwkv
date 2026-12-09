# SPDX-License-Identifier: Apache-2.0
"""CPU-only Torch extension; no separate binding package or Rust toolchain."""

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def extension():
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name="jrwkv_tokenizer",
        cpp_sources=r"""
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "rwkv_tokenizer.hpp"
namespace py = pybind11;
static const rwkv::TrieTokenizer tokenizer;
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("encode", [](const std::string& text) { return tokenizer.encode(text); },
          py::call_guard<py::gil_scoped_release>());
    m.def("encode_bytes", [](const std::string& bytes) {
        return tokenizer.encode(bytes);
    }, py::call_guard<py::gil_scoped_release>());
    m.def("decode_bytes", [](const py::iterable& input) {
        std::vector<int32_t> ids;
        for (const auto& item : input) {
            if (!py::isinstance<py::int_>(item) || py::isinstance<py::bool_>(item))
                throw py::type_error("token IDs must be integers");
            int64_t id = py::cast<int64_t>(item);
            if (id < 0 || id > VOCAB_COUNT)
                throw py::value_error("token ID is outside the RWKV vocabulary");
            ids.push_back(static_cast<int32_t>(id));
        }
        std::vector<uint8_t> bytes;
        { py::gil_scoped_release release; bytes = tokenizer.decode_bytes(ids); }
        return py::bytes(bytes.empty() ? "" :
                         reinterpret_cast<const char*>(bytes.data()), bytes.size());
    });
    m.def("vocab_size", [] { return VOCAB_COUNT + 1; });
    m.def("memory_usage", [] { return tokenizer.memory_usage(); });
}
""",
        extra_include_paths=[str(Path(__file__).parent)],
        extra_cflags=["-O3"],
        with_cuda=False,
    )
