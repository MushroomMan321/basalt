// src/models/nemochonk/adapter.hpp - NemoChonk model adapter factory and Tekken v15 pre-tokenizer entry point.
#pragma once

#include "basalt/model/adapter.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace basalt::models::nemochonk {

std::unique_ptr<model::ModelAdapter> make_adapter();

/// Pre-tokenizer matching tekken.json v15 (`n4-v6`) regex word/digit/punct/whitespace splits.
void pretok_nemochonk(const char* text, size_t size, std::vector<size_t>& ends);

}  // namespace basalt::models::nemochonk
