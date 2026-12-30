#pragma once

#include "veriton/Common.h"

#include <cstdint>
#include <z3.h>

namespace veriton {

inline uint64_t maskBW(uint64_t v, unsigned bw) { return maskBits(v, bw); }

inline int64_t sextBW(uint64_t v, unsigned bw) { return sextBits(v, bw); }

// Bounded O(1) sound bit-level known-bits analysis (knownZero & knownOne == 0).
void computeKnownBits(Z3_context c, Z3_ast ast, unsigned bw, uint64_t &knownZero,
                      uint64_t &knownOne, unsigned depth = 0);

} // namespace veriton
