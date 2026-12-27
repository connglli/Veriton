#pragma once

#include <z3.h>
#include <cstdint>

namespace veriton {

inline uint64_t maskBW(uint64_t v, unsigned bw) {
  return (bw >= 64) ? v : (v & ((1ULL << bw) - 1ULL));
}

inline int64_t sextBW(uint64_t v, unsigned bw) {
  if (bw >= 64)
    return static_cast<int64_t>(v);
  v &= (1ULL << bw) - 1ULL;
  uint64_t signBit = 1ULL << (bw - 1);
  return (v & signBit) ? static_cast<int64_t>(v | (~0ULL << bw))
                       : static_cast<int64_t>(v);
}

// Bounded O(1) sound bit-level known-bits analysis (knownZero & knownOne == 0).
void computeKnownBits(Z3_context c, Z3_ast ast, unsigned bw,
                      uint64_t &knownZero, uint64_t &knownOne,
                      unsigned depth = 0);

} // namespace veriton
