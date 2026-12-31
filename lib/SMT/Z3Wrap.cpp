#include "veriton/Z3Wrap.h"
#include "KnownBits.h"

#include <bit>
#include <optional>
#include <unordered_set>

namespace veriton {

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

static bool containsBoolOpTerm(Z3_context ctx, Z3_ast root, Z3_ast needle, Z3_decl_kind kind) {
  unsigned budget = 16;
  Z3_ast cur = root;
  while (budget > 0 && Z3_get_ast_kind(ctx, cur) == Z3_APP_AST) {
    Z3_app app = Z3_to_app(ctx, cur);
    if (Z3_get_decl_kind(ctx, Z3_get_app_decl(ctx, app)) != kind)
      break;
    unsigned n = Z3_get_app_num_args(ctx, app);
    for (unsigned i = 0; i < n && budget > 0; ++i, --budget) {
      if (Z3_get_app_arg(ctx, app, i) == needle)
        return true;
    }
    if (n != 2)
      break;
    cur = Z3_get_app_arg(ctx, app, 0);
  }
  return false;
}

static bool isNotOf(Z3_context ctx, Z3_ast maybeNot, Z3_ast target) {
  if (Z3_get_ast_kind(ctx, maybeNot) != Z3_APP_AST)
    return false;
  Z3_app app = Z3_to_app(ctx, maybeNot);
  return Z3_get_decl_kind(ctx, Z3_get_app_decl(ctx, app)) == Z3_OP_NOT &&
         Z3_get_app_arg(ctx, app, 0) == target;
}

static bool isContradictoryAnd(Z3_context ctx, Z3_ast lhs, Z3_ast rhs) {
  if (Z3_get_ast_kind(ctx, rhs) != Z3_APP_AST)
    return false;
  Z3_app app = Z3_to_app(ctx, rhs);
  if (Z3_get_decl_kind(ctx, Z3_get_app_decl(ctx, app)) != Z3_OP_NOT)
    return false;
  Z3_ast inner = Z3_get_app_arg(ctx, app, 0);
  if (inner == lhs)
    return true;
  if (containsBoolOpTerm(ctx, lhs, inner, Z3_OP_AND))
    return true;
  return containsBoolOpTerm(ctx, inner, lhs, Z3_OP_OR);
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
  if (isContradictoryAnd(ctx_, ast_, o.ast_) || isContradictoryAnd(ctx_, o.ast_, ast_))
    return Z3Expr(ctx_, Z3_mk_false(ctx_));
  if (containsBoolOpTerm(ctx_, ast_, o.ast_, Z3_OP_AND))
    return *this;
  if (containsBoolOpTerm(ctx_, o.ast_, ast_, Z3_OP_AND))
    return o;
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
  if (isNotOf(ctx_, ast_, o.ast_) || isNotOf(ctx_, o.ast_, ast_))
    return Z3Expr(ctx_, Z3_mk_true(ctx_));
  if (containsBoolOpTerm(ctx_, ast_, o.ast_, Z3_OP_OR))
    return *this;
  if (containsBoolOpTerm(ctx_, o.ast_, ast_, Z3_OP_OR))
    return o;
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
      // Peel zext(x, k) == numeral(c) -> x == c (if upper k bits of c are 0, else false).
      auto peelZextEqConst = [&](Z3_ast lhs, uint64_t c) -> std::optional<Z3Expr> {
        if (Z3_get_ast_kind(ctx_, lhs) != Z3_APP_AST)
          return std::nullopt;
        Z3_app app = Z3_to_app(ctx_, lhs);
        if (Z3_get_decl_kind(ctx_, Z3_get_app_decl(ctx_, app)) != Z3_OP_ZERO_EXT ||
            Z3_get_app_num_args(ctx_, app) != 1)
          return std::nullopt;
        Z3Expr inner(ctx_, Z3_get_app_arg(ctx_, app, 0));
        unsigned wIn = inner.bvSize();
        if (wIn > 0 && wIn < 64) {
          if ((c >> wIn) != 0)
            return Z3Expr(ctx_, Z3_mk_false(ctx_));
          return inner.eq(mkBV(c, wIn));
        }
        return std::nullopt;
      };
      if (o.isBVNumeral(b)) {
        if (auto r = peelZextEqConst(ast_, b))
          return *r;
      } else if (isBVNumeral(a)) {
        if (auto r = peelZextEqConst(o.ast_, a))
          return *r;
      }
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
  // Fold (x + c1) + c2 -> x + (c1 + c2) and c2 + (x + c1) -> x + (c1 + c2).
  auto splitAddConst = [&](Z3_ast n, Z3Expr &base, uint64_t &cOut) -> bool {
    if (Z3_get_ast_kind(ctx_, n) != Z3_APP_AST)
      return false;
    Z3_app app = Z3_to_app(ctx_, n);
    if (Z3_get_decl_kind(ctx_, Z3_get_app_decl(ctx_, app)) != Z3_OP_BADD ||
        Z3_get_app_num_args(ctx_, app) != 2)
      return false;
    Z3Expr lhs(ctx_, Z3_get_app_arg(ctx_, app, 0));
    Z3Expr rhs(ctx_, Z3_get_app_arg(ctx_, app, 1));
    if (rhs.isBVNumeral(cOut)) {
      base = lhs;
      return true;
    }
    if (lhs.isBVNumeral(cOut)) {
      base = rhs;
      return true;
    }
    return false;
  };
  if (bw <= 64) {
    // Fold concat(hi, lo_const) + c -> concat(hi, lo_const + c) when no carry escapes low bits.
    auto foldConcatAdd = [&](Z3_ast x, uint64_t c) -> std::optional<Z3Expr> {
      if (Z3_get_ast_kind(ctx_, x) != Z3_APP_AST)
        return std::nullopt;
      Z3_app app = Z3_to_app(ctx_, x);
      if (Z3_get_decl_kind(ctx_, Z3_get_app_decl(ctx_, app)) != Z3_OP_CONCAT ||
          Z3_get_app_num_args(ctx_, app) != 2)
        return std::nullopt;
      Z3Expr hiPart(ctx_, Z3_get_app_arg(ctx_, app, 0));
      Z3Expr loPart(ctx_, Z3_get_app_arg(ctx_, app, 1));
      unsigned wLo = loPart.bvSize();
      uint64_t vLo = 0;
      if (wLo > 0 && wLo < 64 && loPart.isBVNumeral(vLo)) {
        uint64_t limit = 1ULL << wLo;
        if (c < limit && vLo < limit && vLo + c < limit)
          return hiPart.concat(mkBV(vLo + c, wLo));
      }
      return std::nullopt;
    };
    if (cb) {
      if (auto folded = foldConcatAdd(ast_, b))
        return *folded;
    } else if (ca) {
      if (auto folded = foldConcatAdd(o.ast_, a))
        return *folded;
    }
    Z3Expr baseA, baseB;
    uint64_t c1 = 0, c2 = 0;
    if (cb && splitAddConst(ast_, baseA, c1))
      return baseA.bvadd(mkBV(maskBW(c1 + b, bw), bw));
    if (ca && splitAddConst(o.ast_, baseB, c2))
      return baseB.bvadd(mkBV(maskBW(a + c2, bw), bw));
    if (!ca && !cb && splitAddConst(ast_, baseA, c1) && splitAddConst(o.ast_, baseB, c2) &&
        maskBW(c1 + c2, bw) == 0)
      return baseA.bvadd(baseB);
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
  if (bw <= 64 && (ca || cb)) {
    auto splitMulConst = [&](Z3_ast n, Z3Expr &base, uint64_t &cOut) -> bool {
      if (Z3_get_ast_kind(ctx_, n) != Z3_APP_AST)
        return false;
      Z3_app app = Z3_to_app(ctx_, n);
      if (Z3_get_decl_kind(ctx_, Z3_get_app_decl(ctx_, app)) != Z3_OP_BMUL ||
          Z3_get_app_num_args(ctx_, app) != 2)
        return false;
      Z3Expr lhs(ctx_, Z3_get_app_arg(ctx_, app, 0));
      Z3Expr rhs(ctx_, Z3_get_app_arg(ctx_, app, 1));
      if (rhs.isBVNumeral(cOut)) {
        base = lhs;
        return true;
      }
      if (lhs.isBVNumeral(cOut)) {
        base = rhs;
        return true;
      }
      return false;
    };
    Z3Expr base;
    uint64_t c1 = 0;
    if (cb && splitMulConst(ast_, base, c1))
      return base.bvmul(mkBV(maskBW(c1 * b, bw), bw));
    if (ca && splitMulConst(o.ast_, base, c1))
      return base.bvmul(mkBV(maskBW(a * c1, bw), bw));
  }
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
      auto foldConcatOr = [&](Z3_ast x, uint64_t c) -> std::optional<Z3Expr> {
        if (Z3_get_ast_kind(ctx_, x) != Z3_APP_AST)
          return std::nullopt;
        Z3_app app = Z3_to_app(ctx_, x);
        if (Z3_get_decl_kind(ctx_, Z3_get_app_decl(ctx_, app)) != Z3_OP_CONCAT ||
            Z3_get_app_num_args(ctx_, app) != 2)
          return std::nullopt;
        Z3Expr hiPart(ctx_, Z3_get_app_arg(ctx_, app, 0));
        Z3Expr loPart(ctx_, Z3_get_app_arg(ctx_, app, 1));
        unsigned wLo = loPart.bvSize();
        uint64_t vLo = 0;
        if (wLo > 0 && wLo < 64 && loPart.isBVNumeral(vLo) && (c >> wLo) == 0)
          return hiPart.concat(mkBV(vLo | c, wLo));
        return std::nullopt;
      };
      if (cb) {
        if (auto folded = foldConcatOr(ast_, b))
          return *folded;
        uint64_t zA = 0, oA = 0;
        computeKnownBits(ctx_, ast_, bw, zA, oA);
        if ((oA & b) == b)
          return *this;
        if (zA == ones)
          return o;
        unsigned tz = static_cast<unsigned>(std::countr_zero(~zA));
        if (tz > 0 && tz < 64 && b < (1ULL << tz))
          return bvadd(o);
      } else if (ca) {
        if (auto folded = foldConcatOr(o.ast_, a))
          return *folded;
        uint64_t zB = 0, oB = 0;
        computeKnownBits(ctx_, o.ast_, bw, zB, oB);
        if ((oB & a) == a)
          return o;
        if (zB == ones)
          return *this;
        unsigned tz = static_cast<unsigned>(std::countr_zero(~zB));
        if (tz > 0 && tz < 64 && a < (1ULL << tz))
          return o.bvadd(*this);
      }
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

static std::optional<bool> compareIntervalBounds(uint64_t minA, uint64_t maxA, uint64_t minB,
                                                 uint64_t maxB, bool isLt, bool isEq) {
  if (isLt) {
    if (isEq) {
      if (maxA <= minB)
        return true;
      if (minA > maxB)
        return false;
    } else {
      if (maxA < minB)
        return true;
      if (minA >= maxB)
        return false;
    }
  } else {
    if (isEq) {
      if (minA >= maxB)
        return true;
      if (maxA < minB)
        return false;
    } else {
      if (minA > maxB)
        return true;
      if (maxA <= minB)
        return false;
    }
  }
  return std::nullopt;
}

static std::optional<bool> tryFoldSignedCmp(Z3_context c, Z3_ast a, Z3_ast b, unsigned bw,
                                            bool isLt, bool isEq) {
  if (bw == 0 || bw > 64)
    return std::nullopt;
  uint64_t zA = 0, oA = 0, zB = 0, oB = 0;
  computeKnownBits(c, a, bw, zA, oA);
  computeKnownBits(c, b, bw, zB, oB);
  uint64_t sb = 1ULL << (bw - 1);
  uint64_t full = maskBW(~0ULL, bw);
  auto signedBounds = [&](uint64_t z, uint64_t o, uint64_t &lo, uint64_t &hi) {
    if ((z | o) & sb) {
      // Flip sign bit to map signed order to unsigned order in [0, 2^bw).
      lo = (o ^ sb) & full;
      hi = (maskBW(~z, bw) ^ sb) & full;
    } else {
      lo = o & ~sb;
      hi = (maskBW(~z, bw) | sb) & full;
    }
  };
  uint64_t minA = 0, maxA = 0, minB = 0, maxB = 0;
  signedBounds(zA, oA, minA, maxA);
  signedBounds(zB, oB, minB, maxB);
  return compareIntervalBounds(minA, maxA, minB, maxB, isLt, isEq);
}

static std::optional<bool> tryFoldUnsignedCmp(Z3_context c, Z3_ast a, Z3_ast b, unsigned bw,
                                              bool isLt, bool isEq) {
  if (bw == 0 || bw > 64)
    return std::nullopt;
  uint64_t zA = 0, oA = 0, zB = 0, oB = 0;
  computeKnownBits(c, a, bw, zA, oA);
  computeKnownBits(c, b, bw, zB, oB);
  return compareIntervalBounds(oA, maskBW(~zA, bw), oB, maskBW(~zB, bw), isLt, isEq);
}

Z3Expr Z3Expr::bvslt(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return Z3Expr(ctx_, Z3_mk_false(ctx_));
  unsigned bw = bvSize();
  uint64_t a = 0, b = 0;
  if (isBVNumeral(a) && o.isBVNumeral(b) && bw <= 64)
    return Z3Expr(ctx_, sextBW(a, bw) < sextBW(b, bw) ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  if (auto r = tryFoldSignedCmp(ctx_, ast_, o.ast_, bw, /*isLt=*/true, /*isEq=*/false))
    return Z3Expr(ctx_, *r ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  return Z3Expr(ctx_, Z3_mk_bvslt(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvsle(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return Z3Expr(ctx_, Z3_mk_true(ctx_));
  unsigned bw = bvSize();
  uint64_t a = 0, b = 0;
  if (isBVNumeral(a) && o.isBVNumeral(b) && bw <= 64)
    return Z3Expr(ctx_, sextBW(a, bw) <= sextBW(b, bw) ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  if (auto r = tryFoldSignedCmp(ctx_, ast_, o.ast_, bw, /*isLt=*/true, /*isEq=*/true))
    return Z3Expr(ctx_, *r ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  return Z3Expr(ctx_, Z3_mk_bvsle(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvsgt(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return Z3Expr(ctx_, Z3_mk_false(ctx_));
  unsigned bw = bvSize();
  uint64_t a = 0, b = 0;
  if (isBVNumeral(a) && o.isBVNumeral(b) && bw <= 64)
    return Z3Expr(ctx_, sextBW(a, bw) > sextBW(b, bw) ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  if (auto r = tryFoldSignedCmp(ctx_, ast_, o.ast_, bw, /*isLt=*/false, /*isEq=*/false))
    return Z3Expr(ctx_, *r ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  return Z3Expr(ctx_, Z3_mk_bvsgt(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvsge(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return Z3Expr(ctx_, Z3_mk_true(ctx_));
  unsigned bw = bvSize();
  uint64_t a = 0, b = 0;
  if (isBVNumeral(a) && o.isBVNumeral(b) && bw <= 64)
    return Z3Expr(ctx_, sextBW(a, bw) >= sextBW(b, bw) ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  if (auto r = tryFoldSignedCmp(ctx_, ast_, o.ast_, bw, /*isLt=*/false, /*isEq=*/true))
    return Z3Expr(ctx_, *r ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  return Z3Expr(ctx_, Z3_mk_bvsge(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvult(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return Z3Expr(ctx_, Z3_mk_false(ctx_));
  unsigned bw = bvSize();
  uint64_t a = 0, b = 0;
  if (isBVNumeral(a) && o.isBVNumeral(b) && bw <= 64)
    return Z3Expr(ctx_, a < b ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  if (auto r = tryFoldUnsignedCmp(ctx_, ast_, o.ast_, bw, /*isLt=*/true, /*isEq=*/false))
    return Z3Expr(ctx_, *r ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  return Z3Expr(ctx_, Z3_mk_bvult(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvule(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return Z3Expr(ctx_, Z3_mk_true(ctx_));
  unsigned bw = bvSize();
  uint64_t a = 0, b = 0;
  if (isBVNumeral(a) && o.isBVNumeral(b) && bw <= 64)
    return Z3Expr(ctx_, a <= b ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  if (auto r = tryFoldUnsignedCmp(ctx_, ast_, o.ast_, bw, /*isLt=*/true, /*isEq=*/true))
    return Z3Expr(ctx_, *r ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  return Z3Expr(ctx_, Z3_mk_bvule(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvugt(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return Z3Expr(ctx_, Z3_mk_false(ctx_));
  unsigned bw = bvSize();
  uint64_t a = 0, b = 0;
  if (isBVNumeral(a) && o.isBVNumeral(b) && bw <= 64)
    return Z3Expr(ctx_, a > b ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  if (auto r = tryFoldUnsignedCmp(ctx_, ast_, o.ast_, bw, /*isLt=*/false, /*isEq=*/false))
    return Z3Expr(ctx_, *r ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  return Z3Expr(ctx_, Z3_mk_bvugt(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::bvuge(const Z3Expr &o) const {
  if (ast_ == o.ast_)
    return Z3Expr(ctx_, Z3_mk_true(ctx_));
  unsigned bw = bvSize();
  uint64_t a = 0, b = 0;
  if (isBVNumeral(a) && o.isBVNumeral(b) && bw <= 64)
    return Z3Expr(ctx_, a >= b ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  if (auto r = tryFoldUnsignedCmp(ctx_, ast_, o.ast_, bw, /*isLt=*/false, /*isEq=*/true))
    return Z3Expr(ctx_, *r ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
  return Z3Expr(ctx_, Z3_mk_bvuge(ctx_, ast_, o.ast_));
}

Z3Expr Z3Expr::zext(unsigned extra) const {
  if (!extra)
    return *this;
  uint64_t a = 0;
  unsigned bw = bvSize();
  if (bw + extra <= 64 && isBVNumeral(a))
    return mkBV(a, bw + extra);
  if (Z3_get_ast_kind(ctx_, ast_) == Z3_APP_AST) {
    Z3_app app = Z3_to_app(ctx_, ast_);
    if (Z3_get_decl_kind(ctx_, Z3_get_app_decl(ctx_, app)) == Z3_OP_ZERO_EXT &&
        Z3_get_app_num_args(ctx_, app) == 1) {
      Z3Expr inner(ctx_, Z3_get_app_arg(ctx_, app, 0));
      return inner.zext((bw - inner.bvSize()) + extra);
    }
  }
  return Z3Expr(ctx_, Z3_mk_zero_ext(ctx_, extra, ast_));
}

Z3Expr Z3Expr::sext(unsigned extra) const {
  if (!extra)
    return *this;
  uint64_t a = 0;
  unsigned bw = bvSize();
  if (bw + extra <= 64 && isBVNumeral(a))
    return mkBV(maskBW(static_cast<uint64_t>(sextBW(a, bw)), bw + extra), bw + extra);
  if (bw <= 64) {
    uint64_t z = 0, o = 0;
    computeKnownBits(ctx_, ast_, bw, z, o);
    if ((z >> (bw - 1)) & 1ULL)
      return zext(extra);
  }
  if (Z3_get_ast_kind(ctx_, ast_) == Z3_APP_AST) {
    Z3_app app = Z3_to_app(ctx_, ast_);
    if (Z3_get_decl_kind(ctx_, Z3_get_app_decl(ctx_, app)) == Z3_OP_SIGN_EXT &&
        Z3_get_app_num_args(ctx_, app) == 1) {
      Z3Expr inner(ctx_, Z3_get_app_arg(ctx_, app, 0));
      return inner.sext((bw - inner.bvSize()) + extra);
    }
  }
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
    if (dk == Z3_OP_BADD && lo == 0 && Z3_get_app_num_args(ctx_, app) == 2) {
      auto narrowsCleanly = [&](Z3_ast x) {
        Z3_ast_kind k = Z3_get_ast_kind(ctx_, x);
        if (k == Z3_NUMERAL_AST)
          return true;
        if (k == Z3_APP_AST) {
          Z3_decl_kind d = Z3_get_decl_kind(ctx_, Z3_get_app_decl(ctx_, Z3_to_app(ctx_, x)));
          return d == Z3_OP_ZERO_EXT || d == Z3_OP_SIGN_EXT || d == Z3_OP_CONCAT;
        }
        return false;
      };
      Z3_ast a0 = Z3_get_app_arg(ctx_, app, 0);
      Z3_ast a1 = Z3_get_app_arg(ctx_, app, 1);
      if (narrowsCleanly(a0) && narrowsCleanly(a1))
        return Z3Expr(ctx_, a0).extract(hi, 0).bvadd(Z3Expr(ctx_, a1).extract(hi, 0));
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

Z3Expr Z3Ctx::bvToFPSigned(const Z3Expr &rm, const Z3Expr &bv, const Z3Sort &dst) const {
  Z3_ast a = bv.raw();
  if (Z3_get_ast_kind(ctx_, a) == Z3_APP_AST) {
    Z3_app app = Z3_to_app(ctx_, a);
    if (Z3_get_decl_kind(ctx_, Z3_get_app_decl(ctx_, app)) == Z3_OP_SIGN_EXT &&
        Z3_get_app_num_args(ctx_, app) == 1) {
      Z3Expr inner(ctx_, Z3_get_app_arg(ctx_, app, 0));
      if (inner.bvSize() >= 2)
        return Z3Expr(ctx_, Z3_mk_fpa_to_fp_signed(ctx_, rm.raw(), inner.raw(), dst.raw()));
    }
  }
  return Z3Expr(ctx_, Z3_mk_fpa_to_fp_signed(ctx_, rm.raw(), a, dst.raw()));
}

Z3Expr Z3Ctx::bvToFPUnsigned(const Z3Expr &rm, const Z3Expr &bv, const Z3Sort &dst) const {
  Z3_ast a = bv.raw();
  if (Z3_get_ast_kind(ctx_, a) == Z3_APP_AST) {
    Z3_app app = Z3_to_app(ctx_, a);
    if (Z3_get_decl_kind(ctx_, Z3_get_app_decl(ctx_, app)) == Z3_OP_ZERO_EXT &&
        Z3_get_app_num_args(ctx_, app) == 1) {
      Z3Expr inner(ctx_, Z3_get_app_arg(ctx_, app, 0));
      if (inner.bvSize() >= 1)
        return Z3Expr(ctx_, Z3_mk_fpa_to_fp_unsigned(ctx_, rm.raw(), inner.raw(), dst.raw()));
    }
  }
  return Z3Expr(ctx_, Z3_mk_fpa_to_fp_unsigned(ctx_, rm.raw(), a, dst.raw()));
}

Z3Expr Z3Ctx::fpFromBV(const Z3Expr &bv, const Z3Sort &s) const {
  Z3_ast a = bv.raw();
  if (Z3_get_ast_kind(ctx_, a) == Z3_APP_AST) {
    Z3_app app = Z3_to_app(ctx_, a);
    Z3_decl_kind dk = Z3_get_decl_kind(ctx_, Z3_get_app_decl(ctx_, app));
    if (dk == Z3_OP_BXOR && Z3_get_app_num_args(ctx_, app) == 2) {
      unsigned eb = s.fpEBits(), sb = s.fpSBits(), bw = eb + sb;
      if (bw >= 4 && bw <= 64) {
        uint64_t signBit = 1ULL << (bw - 1);
        Z3Expr lhs(ctx_, Z3_get_app_arg(ctx_, app, 0));
        Z3Expr rhs(ctx_, Z3_get_app_arg(ctx_, app, 1));
        uint64_t cv = 0;
        if (rhs.isBVNumeral(cv) && cv == signBit)
          return fpFromBV(lhs, s).fpNeg();
        if (lhs.isBVNumeral(cv) && cv == signBit)
          return fpFromBV(rhs, s).fpNeg();
      }
    }
    if (dk == Z3_OP_FPA_TO_IEEE_BV && Z3_get_app_num_args(ctx_, app) == 1) {
      Z3_ast x = Z3_get_app_arg(ctx_, app, 0);
      if (Z3_get_sort_id(ctx_, Z3_get_sort(ctx_, x)) == Z3_get_sort_id(ctx_, s.raw()))
        return Z3Expr(ctx_, x);
    }
    if (dk == Z3_OP_ITE && Z3_get_app_num_args(ctx_, app) == 3) {
      Z3_ast g = Z3_get_app_arg(ctx_, app, 0);
      Z3_ast t = Z3_get_app_arg(ctx_, app, 1);
      Z3_ast f = Z3_get_app_arg(ctx_, app, 2);
      if (Z3_get_ast_kind(ctx_, g) == Z3_APP_AST && Z3_get_ast_kind(ctx_, f) == Z3_APP_AST) {
        Z3_app gApp = Z3_to_app(ctx_, g);
        Z3_app fApp = Z3_to_app(ctx_, f);
        if (Z3_get_decl_kind(ctx_, Z3_get_app_decl(ctx_, gApp)) == Z3_OP_FPA_IS_NAN &&
            Z3_get_app_num_args(ctx_, gApp) == 1 &&
            Z3_get_decl_kind(ctx_, Z3_get_app_decl(ctx_, fApp)) == Z3_OP_FPA_TO_IEEE_BV &&
            Z3_get_app_num_args(ctx_, fApp) == 1 &&
            Z3_get_app_arg(ctx_, gApp, 0) == Z3_get_app_arg(ctx_, fApp, 0)) {
          Z3_ast x = Z3_get_app_arg(ctx_, fApp, 0);
          uint64_t qBits = 0;
          Z3Expr tExpr(ctx_, t);
          unsigned eb = s.fpEBits(), sb = s.fpSBits(), mb = sb - 1;
          if (Z3_get_sort_id(ctx_, Z3_get_sort(ctx_, x)) == Z3_get_sort_id(ctx_, s.raw()) &&
              eb + sb <= 64 && tExpr.isBVNumeral(qBits)) {
            uint64_t expMask = ((1ULL << eb) - 1ULL) << mb;
            uint64_t mantMask = (1ULL << mb) - 1ULL;
            if ((qBits & expMask) == expMask && (qBits & mantMask) != 0)
              return Z3Expr(ctx_, x);
          }
        }
      }
    }
  }
  return Z3Expr(ctx_, Z3_mk_fpa_to_fp_bv(ctx_, a, s.raw()));
}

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

static Z3Expr mkBoolNary(const Z3Ctx &ctx, const std::vector<Z3Expr> &xs, bool isAnd) {
  if (xs.empty())
    return ctx.boolVal(isAnd);
  std::vector<Z3_ast> raw;
  raw.reserve(xs.size());
  std::unordered_set<Z3_ast> seen;
  bool useSet = xs.size() > 16;
  if (useSet)
    seen.reserve(xs.size());
  for (const auto &x : xs) {
    if (isAnd ? x.isFalse() : x.isTrue())
      return ctx.boolVal(!isAnd);
    if (isAnd ? x.isTrue() : x.isFalse())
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
    return ctx.boolVal(isAnd);
  if (raw.size() == 1)
    return Z3Expr(ctx.raw(), raw[0]);
  Z3_ast out = isAnd ? Z3_mk_and(ctx.raw(), static_cast<unsigned>(raw.size()), raw.data())
                     : Z3_mk_or(ctx.raw(), static_cast<unsigned>(raw.size()), raw.data());
  return Z3Expr(ctx.raw(), out);
}

Z3Expr Z3Ctx::mkAnd(const std::vector<Z3Expr> &xs) const { return mkBoolNary(*this, xs, true); }

Z3Expr Z3Ctx::mkOr(const std::vector<Z3Expr> &xs) const { return mkBoolNary(*this, xs, false); }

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
