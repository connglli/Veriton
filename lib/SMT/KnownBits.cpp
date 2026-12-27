#include "KnownBits.h"

#include <algorithm>
#include <bit>

namespace veriton {

void computeKnownBits(Z3_context c, Z3_ast ast, unsigned bw,
                      uint64_t &knownZero, uint64_t &knownOne,
                      unsigned depth) {
  knownZero = 0;
  knownOne = 0;
  if (bw == 0 || bw > 64 || depth > 6)
    return;
  uint64_t fullMask = maskBW(~0ULL, bw);
  Z3_ast_kind ak = Z3_get_ast_kind(c, ast);
  if (ak == Z3_NUMERAL_AST) {
    uint64_t v = 0;
    if (Z3_get_numeral_uint64(c, ast, &v)) {
      v = maskBW(v, bw);
      knownOne = v;
      knownZero = maskBW(~v, bw);
    }
    return;
  }
  if (ak != Z3_APP_AST)
    return;
  Z3_app app = Z3_to_app(c, ast);
  Z3_func_decl decl = Z3_get_app_decl(c, app);
  Z3_decl_kind dk = Z3_get_decl_kind(c, decl);
  unsigned nargs = Z3_get_app_num_args(c, app);

  switch (dk) {
  case Z3_OP_CONCAT: {
    if (nargs != 2)
      return;
    Z3_ast hi = Z3_get_app_arg(c, app, 0);
    Z3_ast lo = Z3_get_app_arg(c, app, 1);
    unsigned wHi = Z3_get_bv_sort_size(c, Z3_get_sort(c, hi));
    unsigned wLo = Z3_get_bv_sort_size(c, Z3_get_sort(c, lo));
    if (wHi + wLo != bw || wLo >= 64)
      return;
    uint64_t zH = 0, oH = 0, zL = 0, oL = 0;
    computeKnownBits(c, hi, wHi, zH, oH, depth + 1);
    computeKnownBits(c, lo, wLo, zL, oL, depth + 1);
    knownZero = maskBW((zH << wLo) | zL, bw);
    knownOne = maskBW((oH << wLo) | oL, bw);
    return;
  }
  case Z3_OP_ZERO_EXT: {
    if (nargs != 1)
      return;
    Z3_ast in = Z3_get_app_arg(c, app, 0);
    unsigned wIn = Z3_get_bv_sort_size(c, Z3_get_sort(c, in));
    if (wIn >= bw)
      return;
    uint64_t zI = 0, oI = 0;
    computeKnownBits(c, in, wIn, zI, oI, depth + 1);
    uint64_t hiMask = fullMask & ~maskBW(~0ULL, wIn);
    knownZero = zI | hiMask;
    knownOne = oI;
    return;
  }
  case Z3_OP_SIGN_EXT: {
    if (nargs != 1)
      return;
    Z3_ast in = Z3_get_app_arg(c, app, 0);
    unsigned wIn = Z3_get_bv_sort_size(c, Z3_get_sort(c, in));
    if (wIn == 0 || wIn >= bw)
      return;
    uint64_t zI = 0, oI = 0;
    computeKnownBits(c, in, wIn, zI, oI, depth + 1);
    uint64_t signBit = 1ULL << (wIn - 1);
    uint64_t hiMask = fullMask & ~maskBW(~0ULL, wIn);
    knownZero = zI | ((zI & signBit) ? hiMask : 0ULL);
    knownOne = oI | ((oI & signBit) ? hiMask : 0ULL);
    return;
  }
  case Z3_OP_EXTRACT: {
    if (nargs != 1)
      return;
    Z3_ast in = Z3_get_app_arg(c, app, 0);
    unsigned wIn = Z3_get_bv_sort_size(c, Z3_get_sort(c, in));
    if (wIn > 64)
      return;
    unsigned lo = static_cast<unsigned>(Z3_get_decl_int_parameter(c, decl, 1));
    uint64_t zI = 0, oI = 0;
    computeKnownBits(c, in, wIn, zI, oI, depth + 1);
    knownZero = maskBW(zI >> lo, bw);
    knownOne = maskBW(oI >> lo, bw);
    return;
  }
  case Z3_OP_BAND: {
    if (nargs != 2)
      return;
    uint64_t zA = 0, oA = 0, zB = 0, oB = 0;
    computeKnownBits(c, Z3_get_app_arg(c, app, 0), bw, zA, oA, depth + 1);
    computeKnownBits(c, Z3_get_app_arg(c, app, 1), bw, zB, oB, depth + 1);
    knownZero = (zA | zB) & fullMask;
    knownOne = (oA & oB) & fullMask;
    return;
  }
  case Z3_OP_BOR: {
    if (nargs != 2)
      return;
    uint64_t zA = 0, oA = 0, zB = 0, oB = 0;
    computeKnownBits(c, Z3_get_app_arg(c, app, 0), bw, zA, oA, depth + 1);
    computeKnownBits(c, Z3_get_app_arg(c, app, 1), bw, zB, oB, depth + 1);
    knownZero = (zA & zB) & fullMask;
    knownOne = (oA | oB) & fullMask;
    return;
  }
  case Z3_OP_BXOR: {
    if (nargs != 2)
      return;
    uint64_t zA = 0, oA = 0, zB = 0, oB = 0;
    computeKnownBits(c, Z3_get_app_arg(c, app, 0), bw, zA, oA, depth + 1);
    computeKnownBits(c, Z3_get_app_arg(c, app, 1), bw, zB, oB, depth + 1);
    knownZero = ((zA & zB) | (oA & oB)) & fullMask;
    knownOne = ((zA & oB) | (oA & zB)) & fullMask;
    return;
  }
  case Z3_OP_BNOT: {
    if (nargs != 1)
      return;
    uint64_t zA = 0, oA = 0;
    computeKnownBits(c, Z3_get_app_arg(c, app, 0), bw, zA, oA, depth + 1);
    knownZero = oA & fullMask;
    knownOne = zA & fullMask;
    return;
  }
  case Z3_OP_BADD: {
    if (nargs != 2)
      return;
    uint64_t zA = 0, oA = 0, zB = 0, oB = 0;
    computeKnownBits(c, Z3_get_app_arg(c, app, 0), bw, zA, oA, depth + 1);
    computeKnownBits(c, Z3_get_app_arg(c, app, 1), bw, zB, oB, depth + 1);
    // Low bits below trailing known-zeros of one addend have zero incoming carry.
    unsigned tzA = (zA == fullMask) ? bw : static_cast<unsigned>(std::countr_zero(~zA));
    unsigned tzB = (zB == fullMask) ? bw : static_cast<unsigned>(std::countr_zero(~zB));
    if (tzA > 0) {
      uint64_t m = maskBW(~0ULL, std::min(tzA, bw));
      knownZero |= (zB & m);
      knownOne |= (oB & m);
    }
    if (tzB > 0) {
      uint64_t m = maskBW(~0ULL, std::min(tzB, bw));
      knownZero |= (zA & m);
      knownOne |= (oA & m);
    }
    // High zero bits above MSB(maxA + maxB) when no unsigned overflow occurs.
    uint64_t maxA = maskBW(~zA, bw);
    uint64_t maxB = maskBW(~zB, bw);
    __uint128_t maxSum = static_cast<__uint128_t>(maxA) + static_cast<__uint128_t>(maxB);
    if (bw < 64 && maxSum < (static_cast<__uint128_t>(1) << bw)) {
      unsigned used = (maxSum == 0) ? 0u : static_cast<unsigned>(std::bit_width(static_cast<uint64_t>(maxSum)));
      if (used < bw)
        knownZero |= (fullMask & ~maskBW(~0ULL, used));
    } else if (bw == 64 && maxSum <= ~uint64_t(0)) {
      unsigned used = (maxSum == 0) ? 0u : static_cast<unsigned>(std::bit_width(static_cast<uint64_t>(maxSum)));
      if (used < 64)
        knownZero |= (~maskBW(~0ULL, used));
    }
    knownZero &= fullMask;
    knownOne &= fullMask;
    return;
  }
  case Z3_OP_BMUL: {
    if (nargs != 2)
      return;
    uint64_t zA = 0, oA = 0, zB = 0, oB = 0;
    computeKnownBits(c, Z3_get_app_arg(c, app, 0), bw, zA, oA, depth + 1);
    computeKnownBits(c, Z3_get_app_arg(c, app, 1), bw, zB, oB, depth + 1);
    uint64_t cv = 0;
    auto foldPow2 = [&](uint64_t zOther, uint64_t oOther, Z3_ast constArg) -> bool {
      if (Z3_get_ast_kind(c, constArg) == Z3_NUMERAL_AST &&
          Z3_get_numeral_uint64(c, constArg, &cv) &&
          cv > 0 && (cv & (cv - 1)) == 0) {
        unsigned tz = static_cast<unsigned>(std::countr_zero(cv));
        if (tz < bw) {
          knownZero = maskBW((zOther << tz) | maskBW(~0ULL, tz), bw);
          knownOne = maskBW(oOther << tz, bw);
        } else {
          knownZero = fullMask;
        }
        return true;
      }
      return false;
    };
    if (foldPow2(zA, oA, Z3_get_app_arg(c, app, 1)) ||
        foldPow2(zB, oB, Z3_get_app_arg(c, app, 0)))
      return;
    unsigned tzA = (zA == fullMask) ? bw : static_cast<unsigned>(std::countr_zero(~zA));
    unsigned tzB = (zB == fullMask) ? bw : static_cast<unsigned>(std::countr_zero(~zB));
    unsigned tz = std::min(bw, tzA + tzB);
    if (tz > 0)
      knownZero = maskBW(~0ULL, tz);
    return;
  }
  default:
    return;
  }
}

} // namespace veriton
