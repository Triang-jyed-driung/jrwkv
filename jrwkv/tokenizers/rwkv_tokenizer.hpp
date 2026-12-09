#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "vocab_data.hpp"
#include "trie_data.hpp"

namespace rwkv {
// Immutable double-array trie. All state is static; construction allocates nothing.
class TrieTokenizer {
public:
    std::vector<int32_t> encode(const std::string& text) const {
        return encode_bytes(reinterpret_cast<const uint8_t*>(text.data()), text.size());
    }

    std::vector<int32_t> encode_bytes(const uint8_t* data, size_t len) const {
        std::vector<int32_t> tokens;
        tokens.reserve(len);
        size_t pos = 0;
        while (pos < len) {
            int32_t best = data[pos] + 1;
            size_t next = pos + 1;
            if (next < len) {
                uint32_t node = TRIE_ROOT[(data[pos] << 8) | data[next]];
                size_t cursor = pos + 2;
                while (node) {
                    if (TRIE_TOKEN[node]) { best = TRIE_TOKEN[node]; next = cursor; }
                    uint32_t base = TRIE_BASE[node];
                    if (!base || cursor == len) break;
                    uint32_t child = base + data[cursor++];
                    // Tables include padding for every base + any byte.
                    if (TRIE_CHECK[child] != node) break;
                    node = child;
                }
            }
            tokens.push_back(best);
            pos = next;
        }
        return tokens;
    }

    std::vector<uint8_t> decode_bytes(const std::vector<int32_t>& tokens) const {
        size_t size = 0;
        for (int32_t id : tokens)
            if (id > 0 && id <= static_cast<int32_t>(VOCAB_COUNT))
                size += VOCAB_SPAN[id] >> 24;
        std::vector<uint8_t> result(size);
        size_t pos = 0;
        for (int32_t id : tokens) {
            if (id > 0 && id <= static_cast<int32_t>(VOCAB_COUNT)) {
                uint32_t span = VOCAB_SPAN[id], length = span >> 24;
                std::memcpy(result.data() + pos, VOCAB_DATA + (span & 0xFFFFFF), length);
                pos += length;
            }
        }
        return result;
    }

    std::string decode(const std::vector<int32_t>& tokens) const {
        auto bytes = decode_bytes(tokens);
        return std::string(bytes.begin(), bytes.end());
    }
    size_t vocab_size() const { return VOCAB_COUNT; }
    size_t memory_usage() const {
        return sizeof(*this) + sizeof(VOCAB_DATA) + sizeof(VOCAB_OFFSETS)
             + sizeof(TRIE_ROOT) + sizeof(TRIE_BASE) + sizeof(TRIE_CHECK) + sizeof(TRIE_TOKEN) + sizeof(VOCAB_SPAN);
    }
};
} // namespace rwkv
