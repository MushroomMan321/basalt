// src/models/nemochonk/tokenizer/pretok_nemochonk.cpp - Tekken v15 (n4-v6) UTF-8 pre-tokenizer splitter.
//
// Splits UTF-8 text into byte-offset pieces matching tekken.json v15's regex categories:
//   - optional non-CR/LF/letter/number prefix + letter/mark word runs
//   - right-aligned 1..3 digit runs (\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2})
//   - optional space + punctuation/symbol runs + trailing CR/LF/slash
//   - whitespace + newline runs / trailing whitespace
#include "models/nemochonk/adapter.hpp"

#include "unicode_flags.hpp"

#include <cstdint>
#include <vector>

namespace basalt::models::nemochonk {
namespace {

using program::tokenizer::cpt_flag_table;
using program::tokenizer::decode_cp;
using program::tokenizer::kLetter;
using program::tokenizer::kMark;
using program::tokenizer::kNumber;
using program::tokenizer::kWhitespace;

}  // namespace

void pretok_nemochonk(const char* text, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    if (size == 0) return;
    const auto* s = reinterpret_cast<const uint8_t*>(text);
    const uint16_t* tbl = cpt_flag_table();

    std::vector<uint32_t> cps;
    std::vector<uint16_t> fl;
    std::vector<size_t> pos;
    cps.reserve(size);
    fl.reserve(size);
    pos.reserve(size + 1);

    for (size_t i = 0; i < size;) {
        size_t len = 0;
        const uint32_t cp = decode_cp(s, size, i, len);
        pos.push_back(i);
        cps.push_back(cp);
        fl.push_back(cp < 0x110000u ? tbl[cp] : 0u);
        i += len;
    }
    pos.push_back(size);

    const size_t n = cps.size();
    const auto is_word = [&](size_t i) { return i < n && (fl[i] & (kLetter | kMark)) != 0; };
    const auto is_num = [&](size_t i) { return i < n && (fl[i] & kNumber) != 0; };
    const auto is_ws = [&](size_t i) { return i < n && (fl[i] & kWhitespace) != 0; };
    const auto is_nl = [&](size_t i) { return i < n && (cps[i] == '\r' || cps[i] == '\n'); };
    const auto is_punct = [&](size_t i) { return i < n && !is_ws(i) && !is_word(i) && !is_num(i); };

    size_t i = 0;
    while (i < n) {
        // 1. Word run (with optional leading non-newline non-letter non-number char)
        if (is_word(i) || (!is_nl(i) && !is_num(i) && is_word(i + 1))) {
            size_t j = is_word(i) ? i + 1 : i + 2;
            while (is_word(j)) ++j;
            ends.push_back(pos[j]);
            i = j;
            continue;
        }
        // 2. Right-aligned 3-digit runs (\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})))
        if (is_num(i)) {
            size_t run_end = i + 1;
            while (is_num(run_end)) ++run_end;
            const size_t rem = (run_end - i) % 3;
            const size_t take = rem == 0 ? 3 : rem;
            ends.push_back(pos[i + take]);
            i += take;
            continue;
        }
        // 3. Optional space + punctuation/symbol run + trailing CR/LF/slash
        if (is_punct(i) || (cps[i] == ' ' && is_punct(i + 1))) {
            size_t j = is_punct(i) ? i + 1 : i + 2;
            while (is_punct(j)) ++j;
            while (j < n && (cps[j] == '\r' || cps[j] == '\n' || cps[j] == '/')) ++j;
            ends.push_back(pos[j]);
            i = j;
            continue;
        }
        // 4. Whitespace (newline runs or horizontal whitespace)
        if (is_ws(i)) {
            size_t j = i;
            while (j < n && is_ws(j) && !is_nl(j)) ++j;
            if (j < n && is_nl(j)) {
                while (j < n && is_nl(j)) ++j;
                ends.push_back(pos[j]);
                i = j;
                continue;
            }
            if (j > i + 1 && j < n && !is_ws(j)) {
                // \s+(?!\S): keep the final space for the next word/punct token
                ends.push_back(pos[j - 1]);
                i = j - 1;
                continue;
            }
            ends.push_back(pos[j]);
            i = j;
            continue;
        }
        ends.push_back(pos[i + 1]);
        ++i;
    }
}

}  // namespace basalt::models::nemochonk
