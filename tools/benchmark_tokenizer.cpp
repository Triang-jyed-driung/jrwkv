// Standalone benchmark: g++ -O3 -std=c++17 tools/benchmark_tokenizer.cpp -o /tmp/tokenizer-bench
#include <algorithm>
#include <chrono>
#include <iostream>
#include <fstream>
#include <iterator>
#include <memory>
#include <malloc.h>
#ifndef TOKENIZER_HEADER
#define TOKENIZER_HEADER "../jrwkv/tokenizers/rwkv_tokenizer.hpp"
#endif
#include TOKENIZER_HEADER

using Clock = std::chrono::steady_clock;
static volatile size_t checksum;
static size_t heap_bytes() {
    auto info = mallinfo2();
    return info.uordblks + info.hblkhd;
}
template<class F> double measure(F function, int repeats) {
    std::vector<double> times;
    for (int trial = 0; trial < 5; ++trial) {
        auto start = Clock::now();
        for (int i = 0; i < repeats; ++i) checksum = function();
        times.push_back(std::chrono::duration<double>(Clock::now() - start).count() / repeats);
    }
    std::sort(times.begin(), times.end());
    return times[2];
}
int main(int argc, char** argv) {
    if (argc < 3) return 1;
    std::ofstream encoded(argv[1], std::ios::binary);
    auto before = heap_bytes();
    auto start = Clock::now();
    auto tokenizer = std::make_unique<rwkv::TrieTokenizer>();
    auto init = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    auto heap = heap_bytes() - before;
    std::cout << "{\"init_ms\":" << init << ",\"heap_bytes\":" << heap
              << ",\"reported_bytes\":" << tokenizer->memory_usage()
              << ",\"cases\":[";
    bool first = true;
    for (int file = 2; file < argc; ++file) {
        std::ifstream input(argv[file], std::ios::binary);
        if (!input) return 3;
        const std::string text((std::istreambuf_iterator<char>(input)), {});
        auto ids = tokenizer->encode(text);
        if (tokenizer->decode(ids) != text) return 2;
        uint64_t count = ids.size();
        encoded.write(reinterpret_cast<const char*>(&count), sizeof(count));
        encoded.write(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(int32_t));
        int repeats = std::max<size_t>(3, std::min<size_t>(100000, 32000000 / std::max<size_t>(1, text.size())));
        double encode = measure([&] { return tokenizer->encode(text).size(); }, repeats);
        double decode = measure([&] { return tokenizer->decode_bytes(ids).size(); }, repeats);
        if (!first) std::cout << ',';
        first = false;
        std::cout << "{\"name\":\"" << file - 2 << "\",\"bytes\":" << text.size()
                  << ",\"tokens\":" << ids.size() << ",\"encode_us\":" << encode * 1e6
                  << ",\"encode_MBps\":" << text.size() / encode / 1e6
                  << ",\"decode_MBps\":" << text.size() / decode / 1e6 << '}';
    }
    std::cout << "]}\n";
}
