#include "veriton/Z3Wrap.h"

#include <bit>
#include <unordered_set>

namespace veriton {

namespace {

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
static void computeKnownBits(Z3_context c, Z3_ast ast, unsigned bw,
                             uint64_t &knownZero, uint64_t &knownOne,
                             unsigned depth = 0) {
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
    // Exact known bits when multiplying by a power-of-two constant, or general trailing zeros.
    uint64_t cv = 0;
    if (Z3_get_ast_kind(c, Z3_get_app_arg(c, app, 1)) == Z3_NUMERAL_AST &&
        Z3_get_numeral_uint64(c, Z3_get_app_arg(c, app, 1), &cv) &&
        cv > 0 && (cv & (cv - 1)) == 0) {
      unsigned tz = static_cast<unsigned>(std::countr_zero(cv));
      if (tz < bw) {
        knownZero = maskBW((zA << tz) | maskBW(~0ULL, tz), bw);
        knownOne = maskBW(oA << tz, bw);
      } else {
        knownZero = fullMask;
      }
      return;
    }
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

} // namespace

Z3Expr Z3Expr::mkBV(uint64_t v, unsigned bits) const {
  Z3Sort s(ctx_, Z3_mk_bv_sort(ctx_, bits));
  return Z3Expr(ctx_, Z3_mk_unsigned_int64(ctx_, v, s.raw()));
}

//===----------------------------------------------------------------------===//
// Boolean Ops
//===----------------------------------------------------------------------===//

Z3Expr Z3Expr::lnot() const {
  if (isTrue())
    return Z3Expr(ctx_, Z3_mk_false(ctx_));
  if (isFalse())
    return Z3Expr(ctx_, Z3_mk_true(ctx_));
  if (Z3_get_ast_kind(ctx_, ast_) == Z3_APP_AST) {
    Z3_app app = Z3_to_app(ctx_, ast_);
    if (Z3_get_decl_kind(ctx_, Z3_get_app_decl(ctx_, app)) == Z3_OP_NOT)
      return Z3Expr(ctx_, Z3_get_app_arg(ctx_, app, 0));
  }
  return Z3Expr(ctx_, Z3_mk_not(ctx_, ast_));
}

Z3Expr Z3Expr::land(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return *this;
  if (isFalse() || o.isFalse())
    return Z3Expr(ctx_, Z3_mk_false(ctx_));
  if (isTrue())
    return o;
  if (o.isTrue())
    return *this;
  Z3_ast args[2] = {ast_, o.ast_};
  return Z3Expr(ctx_, Z3_mk_and(ctx_, 2, args));
}

Z3Expr Z3Expr::lor(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return *this;
  if (isTrue() || o.isTrue())
    return Z3Expr(ctx_, Z3_mk_true(ctx_));
  if (isFalse())
    return o;
  if (o.isFalse())
    return *this;
  Z3_ast args[2] = {ast_, o.ast_};
  return Z3Expr(ctx_, Z3_mk_or(ctx_, 2, args));
}

Z3Expr Z3Expr::implies(const Z3Expr &o) const {
  if (ast_ == o.ast_ || isFalse() || o.isTrue())
    return Z3Expr(ctx_, Z3_mk_true(ctx_));
  if (isTrue())
    return o;
  if (o.isFalse())
    return lnot();
  return Z3Expr(ctx_, Z3_mk_implies(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::eq(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return Z3Expr(ctx_, Z3_mk_true(ctx_));
  if (isTrue())
    return o;
  if (o.isTrue())
    return *this;
  if (isFalse())
    return o.lnot();
  if (o.isFalse())
    return lnot();
  uint64_t a = 0, b = 0;
  if (isBVNumeral(a) && o.isBVNumeral(b))
    return Z3Expr(ctx_, a == b ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  if (sort().isBV()) {
    unsigned bw = bvSize();
    if (bw <= 64) {
      uint64_t zA = 0, oA = 0, zB = 0, oB = 0;
      computeKnownBits(ctx_, ast_, bw, zA, oA);
      computeKnownBits(ctx_, o.ast_, bw, zB, oB);
      if ((zA & oB) != 0 || (oA & zB) != 0)
        return Z3Expr(ctx_, Z3_mk_false(ctx_));
    }
  }
  return Z3Expr(ctx_, Z3_mk_eq(ctx_, ast_, o.ast_));
}

//===----------------------------------------------------------------------===//
// Bitvector Ops
//===----------------------------------------------------------------------===//

Z3Expr Z3Expr::bvadd(const Z3Expr &o) const {
  uint64_t a = 0, b = 0;
  bool ca = isBVNumeral(a), cb = o.isBVNumeral(b);
  if (cb && b == 0)
    return *this;
  if (ca && a == 0)
    return o;
  unsigned bw = bvSize();
  if (ca && cb && bw <= 64)
    return mkBV(maskBW(a + b, bw), bw);
  // Fold (x + c1) + c2 -> x + (c1 + c2) to keep pointer/byte offsets flat.
  if (cb && bw <= 64 && Z3_get_ast_kind(ctx_, ast_) == Z3_APP_AST) {
    Z3_app app = Z3_to_app(ctx_, ast_);
    if (Z3_get_decl_kind(ctx_, Z3_get_app_decl(ctx_, app)) == Z3_OP_BADD &&
        Z3_get_app_num_args(ctx_, app) == 2) {
      Z3Expr lhs(ctx_, Z3_get_app_arg(ctx_, app, 0));
      Z3Expr rhs(ctx_, Z3_get_app_arg(ctx_, app, 1));
      uint64_t c1 = 0;
      if (rhs.isBVNumeral(c1))
        return lhs.bvadd(mkBV(maskBW(c1 + b, bw), bw));
      if (lhs.isBVNumeral(c1))
        return rhs.bvadd(mkBV(maskBW(c1 + b, bw), bw));
    }
  }
  return Z3Expr(ctx_, Z3_mk_bvadd(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvsub(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return mkBV(0, bvSize());
  uint64_t a = 0, b = 0;
  bool ca = isBVNumeral(a), cb = o.isBVNumeral(b);
  if (cb && b == 0)
    return *this;
  if (ca && cb) {
    unsigned bw = bvSize();
    if (bw <= 64)
      return mkBV(maskBW(a - b, bw), bw);
  }
  return Z3Expr(ctx_, Z3_mk_bvsub(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvmul(const Z3Expr &o) const {
  uint64_t a = 0, b = 0;
  bool ca = isBVNumeral(a), cb = o.isBVNumeral(b);
  unsigned bw = bvSize();
  if ((ca && a == 0) || (cb && b == 0))
    return mkBV(0, bw);
  if (cb && b == 1)
    return *this;
  if (ca && a == 1)
    return o;
  if (ca && cb && bw <= 64)
    return mkBV(maskBW(a * b, bw), bw);
  return Z3Expr(ctx_, Z3_mk_bvmul(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvneg() const {
  uint64_t a = 0;
  if (isBVNumeral(a)) {
    unsigned bw = bvSize();
    if (bw <= 64)
      return mkBV(maskBW(0ULL - a, bw), bw);
  }
  return Z3Expr(ctx_, Z3_mk_bvneg(ctx_, ast_));
}

Z3Expr Z3Expr::bvand(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return *this;
  uint64_t a = 0, b = 0;
  bool ca = isBVNumeral(a), cb = o.isBVNumeral(b);
  if ((ca && a == 0) || (cb && b == 0))
    return mkBV(0, bvSize());
  if (ca || cb) {
    unsigned bw = bvSize();
    if (bw <= 64) {
      uint64_t ones = maskBW(~0ULL, bw);
      if (ca && a == ones)
        return o;
      if (cb && b == ones)
        return *this;
      if (ca && cb)
        return mkBV(a & b, bw);
      if (cb) {
        uint64_t zA = 0, oA = 0;
        computeKnownBits(ctx_, ast_, bw, zA, oA);
        if ((zA & b) == b)
          return mkBV(0, bw);
        uint64_t cleared = maskBW(~b, bw);
        if ((zA & cleared) == cleared)
          return *this;
      } else if (ca) {
        uint64_t zB = 0, oB = 0;
        computeKnownBits(ctx_, o.ast_, bw, zB, oB);
        if ((zB & a) == a)
          return mkBV(0, bw);
        uint64_t cleared = maskBW(~a, bw);
        if ((zB & cleared) == cleared)
          return o;
      }
    }
  }
  return Z3Expr(ctx_, Z3_mk_bvand(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvor(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return *this;
  uint64_t a = 0, b = 0;
  bool ca = isBVNumeral(a), cb = o.isBVNumeral(b);
  if (ca && a == 0)
    return o;
  if (cb && b == 0)
    return *this;
  if (ca || cb) {
    unsigned bw = bvSize();
    if (bw <= 64) {
      uint64_t ones = maskBW(~0ULL, bw);
      if ((ca && a == ones) || (cb && b == ones))
        return mkBV(ones, bw);
      if (ca && cb)
        return mkBV(a | b, bw);
    }
  }
  return Z3Expr(ctx_, Z3_mk_bvor(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvxor(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return mkBV(0, bvSize());
  uint64_t a = 0, b = 0;
  bool ca = isBVNumeral(a), cb = o.isBVNumeral(b);
  if (ca && a == 0)
    return o;
  if (cb && b == 0)
    return *this;
  if (ca && cb) {
    unsigned bw = bvSize();
    if (bw <= 64)
      return mkBV(maskBW(a ^ b, bw), bw);
  }
  return Z3Expr(ctx_, Z3_mk_bvxor(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvnot() const {
  uint64_t a = 0;
  if (isBVNumeral(a)) {
    unsigned bw = bvSize();
    if (bw <= 64)
      return mkBV(maskBW(~a, bw), bw);
  }
  return Z3Expr(ctx_, Z3_mk_bvnot(ctx_, ast_));
}

Z3Expr Z3Expr::bvshl(const Z3Expr &o) const {
  uint64_t a = 0, b = 0;
  unsigned bw = bvSize();
  if (bw <= 64 && o.isBVNumeral(b)) {
    if (b == 0)
      return *this;
    if (b >= bw)
      return mkBV(0, bw);
    if (isBVNumeral(a))
      return mkBV(maskBW(a << b, bw), bw);
    unsigned sh = static_cast<unsigned>(b);
    return extract(bw - 1 - sh, 0).concat(mkBV(0, sh));
  }
  return Z3Expr(ctx_, Z3_mk_bvshl(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvlshr(const Z3Expr &o) const {
  uint64_t a = 0, b = 0;
  unsigned bw = bvSize();
  if (bw <= 64 && o.isBVNumeral(b)) {
    if (b == 0)
      return *this;
    if (b >= bw)
      return mkBV(0, bw);
    if (isBVNumeral(a))
      return mkBV(maskBW(a, bw) >> b, bw);
    unsigned sh = static_cast<unsigned>(b);
    return extract(bw - 1, sh).zext(sh);
  }
  return Z3Expr(ctx_, Z3_mk_bvlshr(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvashr(const Z3Expr &o) const {
  uint64_t a = 0, b = 0;
  unsigned bw = bvSize();
  if (bw <= 64 && o.isBVNumeral(b)) {
    if (b == 0)
      return *this;
    if (isBVNumeral(a)) {
      unsigned sh = static_cast<unsigned>(std::min<uint64_t>(b, bw - 1));
      return mkBV(maskBW(static_cast<uint64_t>(sextBW(a, bw) >> sh), bw), bw);
    }
    if (b >= bw)
      return extract(bw - 1, bw - 1).sext(bw - 1);
    unsigned sh = static_cast<unsigned>(b);
    return extract(bw - 1, sh).sext(sh);
  }
  return Z3Expr(ctx_, Z3_mk_bvashr(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvsdiv(const Z3Expr &o) const {
  return Z3Expr(ctx_, Z3_mk_bvsdiv(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvudiv(const Z3Expr &o) const {
  uint64_t a = 0, b = 0;
  bool cb = o.isBVNumeral(b);
  if (cb && b != 0) {
    unsigned bw = bvSize();
    if (bw <= 64 && isBVNumeral(a))
      return mkBV(a / b, bw);
    if ((b & (b - 1)) == 0) {
      unsigned tz = static_cast<unsigned>(std::countr_zero(b));
      if (tz == 0)
        return *this;
      if (tz < bw)
        return extract(bw - 1, tz).zext(tz);
    }
  }
  return Z3Expr(ctx_, Z3_mk_bvudiv(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvsrem(const Z3Expr &o) const {
  return Z3Expr(ctx_, Z3_mk_bvsrem(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvurem(const Z3Expr &o) const {
  uint64_t a = 0, b = 0;
  bool cb = o.isBVNumeral(b);
  if (cb && b != 0) {
    unsigned bw = bvSize();
    if (bw <= 64 && isBVNumeral(a))
      return mkBV(a % b, bw);
    if ((b & (b - 1)) == 0) {
      unsigned tz = static_cast<unsigned>(std::countr_zero(b));
      if (tz == 0)
        return mkBV(0, bw);
      if (tz < bw)
        return extract(tz - 1, 0).zext(bw - tz);
    }
  }
  return Z3Expr(ctx_, Z3_mk_bvurem(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvslt(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return Z3Expr(ctx_, Z3_mk_false(ctx_));
  uint64_t a = 0, b = 0;
  if (isBVNumeral(a) && o.isBVNumeral(b)) {
    unsigned bw = bvSize();
    if (bw <= 64)
      return Z3Expr(ctx_, sextBW(a, bw) < sextBW(b, bw) ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  }
  return Z3Expr(ctx_, Z3_mk_bvslt(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvsle(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return Z3Expr(ctx_, Z3_mk_true(ctx_));
  uint64_t a = 0, b = 0;
  if (isBVNumeral(a) && o.isBVNumeral(b)) {
    unsigned bw = bvSize();
    if (bw <= 64)
      return Z3Expr(ctx_, sextBW(a, bw) <= sextBW(b, bw) ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  }
  return Z3Expr(ctx_, Z3_mk_bvsle(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvsgt(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return Z3Expr(ctx_, Z3_mk_false(ctx_));
  uint64_t a = 0, b = 0;
  if (isBVNumeral(a) && o.isBVNumeral(b)) {
    unsigned bw = bvSize();
    if (bw <= 64)
      return Z3Expr(ctx_, sextBW(a, bw) > sextBW(b, bw) ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  }
  return Z3Expr(ctx_, Z3_mk_bvsgt(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvsge(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return Z3Expr(ctx_, Z3_mk_true(ctx_));
  unsigned bw = bvSize();
  uint64_t a = 0, b = 0;
  if (isBVNumeral(a) && o.isBVNumeral(b) && bw <= 64)
    return Z3Expr(ctx_, sextBW(a, bw) >= sextBW(b, bw) ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  if (bw <= 64) {
    uint64_t zA = 0, oA = 0, zB = 0, oB = 0;
    computeKnownBits(ctx_, ast_, bw, zA, oA);
    computeKnownBits(ctx_, o.ast_, bw, zB, oB);
    uint64_t sb = 1ULL << (bw - 1);
    if ((zA & sb) && (oB & sb))
      return Z3Expr(ctx_, Z3_mk_true(ctx_));
    if ((oA & sb) && (zB & sb))
      return Z3Expr(ctx_, Z3_mk_false(ctx_));
    if (((zA & sb) && (zB & sb)) || ((oA & sb) && (oB & sb))) {
      uint64_t minA = oA, maxA = maskBW(~zA, bw);
      uint64_t minB = oB, maxB = maskBW(~zB, bw);
      if (minA >= maxB)
        return Z3Expr(ctx_, Z3_mk_true(ctx_));
      if (maxA < minB)
        return Z3Expr(ctx_, Z3_mk_false(ctx_));
    }
  }
  return Z3Expr(ctx_, Z3_mk_bvsge(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvult(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return Z3Expr(ctx_, Z3_mk_false(ctx_));
  unsigned bw = bvSize();
  uint64_t a = 0, b = 0;
  if (isBVNumeral(a) && o.isBVNumeral(b) && bw <= 64)
    return Z3Expr(ctx_, a < b ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  if (bw <= 64) {
    uint64_t zA = 0, oA = 0, zB = 0, oB = 0;
    computeKnownBits(ctx_, ast_, bw, zA, oA);
    computeKnownBits(ctx_, o.ast_, bw, zB, oB);
    uint64_t minA = oA, maxA = maskBW(~zA, bw);
    uint64_t minB = oB, maxB = maskBW(~zB, bw);
    if (maxA < minB)
      return Z3Expr(ctx_, Z3_mk_true(ctx_));
    if (minA >= maxB)
      return Z3Expr(ctx_, Z3_mk_false(ctx_));
  }
  return Z3Expr(ctx_, Z3_mk_bvult(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvule(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return Z3Expr(ctx_, Z3_mk_true(ctx_));
  unsigned bw = bvSize();
  uint64_t a = 0, b = 0;
  if (isBVNumeral(a) && o.isBVNumeral(b) && bw <= 64)
    return Z3Expr(ctx_, a <= b ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  if (bw <= 64) {
    uint64_t zA = 0, oA = 0, zB = 0, oB = 0;
    computeKnownBits(ctx_, ast_, bw, zA, oA);
    computeKnownBits(ctx_, o.ast_, bw, zB, oB);
    uint64_t minA = oA, maxA = maskBW(~zA, bw);
    uint64_t minB = oB, maxB = maskBW(~zB, bw);
    if (maxA <= minB)
      return Z3Expr(ctx_, Z3_mk_true(ctx_));
    if (minA > maxB)
      return Z3Expr(ctx_, Z3_mk_false(ctx_));
  }
  return Z3Expr(ctx_, Z3_mk_bvule(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvugt(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return Z3Expr(ctx_, Z3_mk_false(ctx_));
  unsigned bw = bvSize();
  uint64_t a = 0, b = 0;
  if (isBVNumeral(a) && o.isBVNumeral(b) && bw <= 64)
    return Z3Expr(ctx_, a > b ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  if (bw <= 64) {
    uint64_t zA = 0, oA = 0, zB = 0, oB = 0;
    computeKnownBits(ctx_, ast_, bw, zA, oA);
    computeKnownBits(ctx_, o.ast_, bw, zB, oB);
    uint64_t minA = oA, maxA = maskBW(~zA, bw);
    uint64_t minB = oB, maxB = maskBW(~zB, bw);
    if (minA > maxB)
      return Z3Expr(ctx_, Z3_mk_true(ctx_));
    if (maxA <= minB)
      return Z3Expr(ctx_, Z3_mk_false(ctx_));
  }
  return Z3Expr(ctx_, Z3_mk_bvugt(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvuge(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return Z3Expr(ctx_, Z3_mk_true(ctx_));
  unsigned bw = bvSize();
  uint64_t a = 0, b = 0;
  if (isBVNumeral(a) && o.isBVNumeral(b) && bw <= 64)
    return Z3Expr(ctx_, a >= b ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  if (bw <= 64) {
    uint64_t zA = 0, oA = 0, zB = 0, oB = 0;
    computeKnownBits(ctx_, ast_, bw, zA, oA);
    computeKnownBits(ctx_, o.ast_, bw, zB, oB);
    uint64_t minA = oA, maxA = maskBW(~zA, bw);
    uint64_t minB = oB, maxB = maskBW(~zB, bw);
    if (minA >= maxB)
      return Z3Expr(ctx_, Z3_mk_true(ctx_));
    if (maxA < minB)
      return Z3Expr(ctx_, Z3_mk_false(ctx_));
  }
  return Z3Expr(ctx_, Z3_mk_bvuge(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::zext(unsigned extra) const {
  if (!extra)
    return *this;
  uint64_t a = 0;
  unsigned bw = bvSize();
  if (bw + extra <= 64 && isBVNumeral(a))
    return mkBV(a, bw + extra);
  return Z3Expr(ctx_, Z3_mk_zero_ext(ctx_, extra, ast_));
}

Z3Expr Z3Expr::sext(unsigned extra) const {
  if (!extra)
    return *this;
  uint64_t a = 0;
  unsigned bw = bvSize();
  if (bw + extra <= 64 && isBVNumeral(a))
    return mkBV(maskBW(static_cast<uint64_t>(sextBW(a, bw)), bw + extra), bw + extra);
  return Z3Expr(ctx_, Z3_mk_sign_ext(ctx_, extra, ast_));
}

Z3Expr Z3Expr::extract(unsigned hi, unsigned lo) const {
  unsigned bw = bvSize();
  if (lo == 0 && hi == bw - 1)
    return *this;
  uint64_t a = 0;
  if (bw <= 64 && isBVNumeral(a)) {
    unsigned outW = hi - lo + 1;
    return mkBV(maskBW(a >> lo, outW), outW);
  }
  if (bw <= 64) {
    uint64_t z = 0, o = 0;
    computeKnownBits(ctx_, ast_, bw, z, o);
    unsigned outW = hi - lo + 1;
    uint64_t outMask = maskBW(~0ULL, outW);
    if ((((z | o) >> lo) & outMask) == outMask)
      return mkBV((o >> lo) & outMask, outW);
  }
  if (Z3_get_ast_kind(ctx_, ast_) == Z3_APP_AST) {
    Z3_app app = Z3_to_app(ctx_, ast_);
    Z3_func_decl decl = Z3_get_app_decl(ctx_, app);
    Z3_decl_kind dk = Z3_get_decl_kind(ctx_, decl);
    if (dk == Z3_OP_EXTRACT) {
      unsigned innerLo = static_cast<unsigned>(Z3_get_decl_int_parameter(ctx_, decl, 1));
      Z3Expr base(ctx_, Z3_get_app_arg(ctx_, app, 0));
      return base.extract(innerLo + hi, innerLo + lo);
    }
    if (dk == Z3_OP_CONCAT && Z3_get_app_num_args(ctx_, app) == 2) {
      Z3Expr hiPart(ctx_, Z3_get_app_arg(ctx_, app, 0));
      Z3Expr loPart(ctx_, Z3_get_app_arg(ctx_, app, 1));
      unsigned wLo = loPart.bvSize();
      if (hi < wLo)
        return loPart.extract(hi, lo);
      if (lo >= wLo)
        return hiPart.extract(hi - wLo, lo - wLo);
    }
    if (dk == Z3_OP_ZERO_EXT) {
      Z3Expr inner(ctx_, Z3_get_app_arg(ctx_, app, 0));
      unsigned wIn = inner.bvSize();
      if (hi < wIn)
        return inner.extract(hi, lo);
      if (lo >= wIn)
        return mkBV(0, hi - lo + 1);
      return inner.extract(wIn - 1, lo).zext(hi - wIn + 1);
    }
    if (dk == Z3_OP_SIGN_EXT) {
      Z3Expr inner(ctx_, Z3_get_app_arg(ctx_, app, 0));
      unsigned wIn = inner.bvSize();
      if (hi < wIn)
        return inner.extract(hi, lo);
    }
  }
  return Z3Expr(ctx_, Z3_mk_extract(ctx_, hi, lo, ast_));
}

Z3Expr Z3Expr::concat(const Z3Expr &lo) const {
  uint64_t a = 0, b = 0;
  if (isBVNumeral(a) && lo.isBVNumeral(b)) {
    unsigned w1 = bvSize(), w2 = lo.bvSize();
    if (w1 + w2 <= 64)
      return mkBV((a << w2) | b, w1 + w2);
  }
  // Fold adjacent extracts from the same bitvector:
  // concat(extract(h1, l1, x), extract(h2, l2, x)) -> extract(h1, l2, x) when l1 == h2 + 1.
  auto asExtract = [&](const Z3Expr &e, Z3_ast &base, unsigned &ehi, unsigned &elo) -> bool {
    if (Z3_get_ast_kind(ctx_, e.raw()) != Z3_APP_AST)
      return false;
    Z3_app app = Z3_to_app(ctx_, e.raw());
    Z3_func_decl decl = Z3_get_app_decl(ctx_, app);
    if (Z3_get_decl_kind(ctx_, decl) != Z3_OP_EXTRACT)
      return false;
    ehi = static_cast<unsigned>(Z3_get_decl_int_parameter(ctx_, decl, 0));
    elo = static_cast<unsigned>(Z3_get_decl_int_parameter(ctx_, decl, 1));
    base = Z3_get_app_arg(ctx_, app, 0);
    return true;
  };
  Z3_ast b1 = nullptr, b2 = nullptr;
  unsigned h1 = 0, l1 = 0, h2 = 0, l2 = 0;
  if (asExtract(lo, b2, h2, l2)) {
    if (asExtract(*this, b1, h1, l1) && b1 == b2 && l1 == h2 + 1)
      return Z3Expr(ctx_, b1).extract(h1, l2);
    // Also handle left-nested concat(prefix, extract(h1, l1, x)) ++ extract(h2, l2, x).
    if (Z3_get_ast_kind(ctx_, ast_) == Z3_APP_AST) {
      Z3_app app = Z3_to_app(ctx_, ast_);
      if (Z3_get_decl_kind(ctx_, Z3_get_app_decl(ctx_, app)) == Z3_OP_CONCAT &&
          Z3_get_app_num_args(ctx_, app) == 2) {
        Z3Expr pfx(ctx_, Z3_get_app_arg(ctx_, app, 0));
        Z3Expr tail(ctx_, Z3_get_app_arg(ctx_, app, 1));
        if (asExtract(tail, b1, h1, l1) && b1 == b2 && l1 == h2 + 1)
          return pfx.concat(Z3Expr(ctx_, b1).extract(h1, l2));
      }
    }
  }
  return Z3Expr(ctx_, Z3_mk_concat(ctx_, ast_, lo.ast_));
}

//===----------------------------------------------------------------------===//
// Z3Ctx Aggregate Constructors
//===----------------------------------------------------------------------===//

Z3Expr Z3Ctx::ite(const Z3Expr &c, const Z3Expr &t, const Z3Expr &f) const {
  if (c.isTrue())
    return t;
  if (c.isFalse())
    return f;
  if (t.raw() == f.raw())
    return t;
  if (t.isTrue())
    return f.isFalse() ? c : c.lor(f);
  if (t.isFalse())
    return f.isTrue() ? c.lnot() : c.lnot().land(f);
  if (f.isFalse())
    return c.land(t);
  if (f.isTrue())
    return c.lnot().lor(t);
  return Z3Expr(ctx_, Z3_mk_ite(ctx_, c.raw(), t.raw(), f.raw()));
}

Z3Expr Z3Ctx::mkAnd(const std::vector<Z3Expr> &xs) const {
  if (xs.empty())
    return boolVal(true);
  std::vector<Z3_ast> raw;
  raw.reserve(xs.size());
  std::unordered_set<Z3_ast> seen;
  bool useSet = xs.size() > 16;
  if (useSet)
    seen.reserve(xs.size());
  for (const auto &x : xs) {
    if (x.isFalse())
      return boolVal(false);
    if (x.isTrue())
      continue;
    Z3_ast a = x.raw();
    if (useSet) {
      if (!seen.insert(a).second)
        continue;
    } else {
      bool dup = false;
      for (Z3_ast prev : raw) {
        if (prev == a) {
          dup = true;
          break;
        }
      }
      if (dup)
        continue;
    }
    raw.push_back(a);
  }
  if (raw.empty())
    return boolVal(true);
  if (raw.size() == 1)
    return Z3Expr(ctx_, raw[0]);
  return Z3Expr(ctx_, Z3_mk_and(ctx_, static_cast<unsigned>(raw.size()), raw.data()));
}

Z3Expr Z3Ctx::mkOr(const std::vector<Z3Expr> &xs) const {
  if (xs.empty())
    return boolVal(false);
  std::vector<Z3_ast> raw;
  raw.reserve(xs.size());
  std::unordered_set<Z3_ast> seen;
  bool useSet = xs.size() > 16;
  if (useSet)
    seen.reserve(xs.size());
  for (const auto &x : xs) {
    if (x.isTrue())
      return boolVal(true);
    if (x.isFalse())
      continue;
    Z3_ast a = x.raw();
    if (useSet) {
      if (!seen.insert(a).second)
        continue;
    } else {
      bool dup = false;
      for (Z3_ast prev : raw) {
        if (prev == a) {
          dup = true;
          break;
        }
      }
      if (dup)
        continue;
    }
    raw.push_back(a);
  }
  if (raw.empty())
    return boolVal(false);
  if (raw.size() == 1)
    return Z3Expr(ctx_, raw[0]);
  return Z3Expr(ctx_, Z3_mk_or(ctx_, static_cast<unsigned>(raw.size()), raw.data()));
}

Z3_func_decl Z3Ctx::mkFuncDecl(const std::string &name, const std::vector<Z3Sort> &dom,
                               const Z3Sort &rng) const {
  std::vector<Z3_sort> ds;
  ds.reserve(dom.size());
  for (const auto &d : dom)
    ds.push_back(d.raw());
  Z3_symbol sym = Z3_mk_string_symbol(ctx_, name.c_str());
  return Z3_mk_func_decl(ctx_, sym, static_cast<unsigned>(ds.size()), ds.data(), rng.raw());
}

Z3Expr Z3Ctx::mkApp(Z3_func_decl f, const std::vector<Z3Expr> &args) const {
  std::vector<Z3_ast> as;
  as.reserve(args.size());
  for (const auto &a : args)
    as.push_back(a.raw());
  return Z3Expr(ctx_, Z3_mk_app(ctx_, f, static_cast<unsigned>(as.size()), as.data()));
}

} // namespace veriton
