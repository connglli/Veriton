#pragma once

// Zero-exception, zero-RTTI RAII C++20 wrapper over Z3's C API (<z3.h>),
// ABI-compatible with LLVM/MLIR/Triton (-fno-exceptions -fno-rtti).

#include <z3.h>
#include <bit>
#include <cassert>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace veriton {

namespace detail {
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
} // namespace detail

class Z3Ctx;
class Z3Sort;
class Z3Expr;
class Z3Model;
class Z3Solver;

class Z3Sort {
public:
  Z3Sort() = default;
  Z3Sort(Z3_context c, Z3_sort s) : ctx_(c), sort_(s) {
    if (sort_)
      Z3_inc_ref(ctx_, Z3_sort_to_ast(ctx_, sort_));
  }
  Z3Sort(const Z3Sort &o) : ctx_(o.ctx_), sort_(o.sort_) {
    if (sort_)
      Z3_inc_ref(ctx_, Z3_sort_to_ast(ctx_, sort_));
  }
  Z3Sort(Z3Sort &&o) noexcept : ctx_(o.ctx_), sort_(o.sort_) {
    o.sort_ = nullptr;
  }
  Z3Sort &operator=(const Z3Sort &o) {
    if (this != &o) {
      if (sort_)
        Z3_dec_ref(ctx_, Z3_sort_to_ast(ctx_, sort_));
      ctx_ = o.ctx_;
      sort_ = o.sort_;
      if (sort_)
        Z3_inc_ref(ctx_, Z3_sort_to_ast(ctx_, sort_));
    }
    return *this;
  }
  Z3Sort &operator=(Z3Sort &&o) noexcept {
    if (this != &o) {
      if (sort_)
        Z3_dec_ref(ctx_, Z3_sort_to_ast(ctx_, sort_));
      ctx_ = o.ctx_;
      sort_ = o.sort_;
      o.sort_ = nullptr;
    }
    return *this;
  }
  ~Z3Sort() {
    if (sort_)
      Z3_dec_ref(ctx_, Z3_sort_to_ast(ctx_, sort_));
  }

  Z3_sort raw() const { return sort_; }
  Z3_context ctx() const { return ctx_; }
  explicit operator bool() const { return sort_ != nullptr; }
  bool isBV() const { return Z3_get_sort_kind(ctx_, sort_) == Z3_BV_SORT; }
  bool isFP() const { return Z3_get_sort_kind(ctx_, sort_) == Z3_FLOATING_POINT_SORT; }
  bool isBool() const { return Z3_get_sort_kind(ctx_, sort_) == Z3_BOOL_SORT; }
  unsigned bvSize() const { return Z3_get_bv_sort_size(ctx_, sort_); }
  bool operator==(const Z3Sort &o) const {
    return ctx_ == o.ctx_ && Z3_is_eq_sort(ctx_, sort_, o.sort_);
  }

private:
  Z3_context ctx_ = nullptr;
  Z3_sort sort_ = nullptr;
};

class Z3Expr {
public:
  Z3Expr() = default;
  Z3Expr(Z3_context c, Z3_ast a) : ctx_(c), ast_(a) {
    if (ast_)
      Z3_inc_ref(ctx_, ast_);
  }
  Z3Expr(const Z3Expr &o) : ctx_(o.ctx_), ast_(o.ast_) {
    if (ast_)
      Z3_inc_ref(ctx_, ast_);
  }
  Z3Expr(Z3Expr &&o) noexcept : ctx_(o.ctx_), ast_(o.ast_) {
    o.ast_ = nullptr;
  }
  Z3Expr &operator=(const Z3Expr &o) {
    if (this != &o) {
      if (ast_)
        Z3_dec_ref(ctx_, ast_);
      ctx_ = o.ctx_;
      ast_ = o.ast_;
      if (ast_)
        Z3_inc_ref(ctx_, ast_);
    }
    return *this;
  }
  Z3Expr &operator=(Z3Expr &&o) noexcept {
    if (this != &o) {
      if (ast_)
        Z3_dec_ref(ctx_, ast_);
      ctx_ = o.ctx_;
      ast_ = o.ast_;
      o.ast_ = nullptr;
    }
    return *this;
  }
  ~Z3Expr() {
    if (ast_)
      Z3_dec_ref(ctx_, ast_);
  }

  Z3_ast raw() const { return ast_; }
  Z3_context ctx() const { return ctx_; }
  explicit operator bool() const { return ast_ != nullptr; }

  Z3Sort sort() const { return Z3Sort(ctx_, Z3_get_sort(ctx_, ast_)); }
  unsigned bvSize() const { return sort().bvSize(); }
  bool isTrue() const { return Z3_get_bool_value(ctx_, ast_) == Z3_L_TRUE; }
  bool isFalse() const { return Z3_get_bool_value(ctx_, ast_) == Z3_L_FALSE; }
  bool isBVNumeral(uint64_t &out) const {
    if (Z3_get_ast_kind(ctx_, ast_) != Z3_NUMERAL_AST)
      return false;
    return Z3_get_numeral_uint64(ctx_, ast_, &out);
  }
  Z3Expr simplify() const { return Z3Expr(ctx_, Z3_simplify(ctx_, ast_)); }
  std::string str() const { return ast_ ? Z3_ast_to_string(ctx_, ast_) : "<null>"; }

  // Boolean ops
  Z3Expr lnot() const {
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
  Z3Expr land(const Z3Expr &o) const {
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
  Z3Expr lor(const Z3Expr &o) const {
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
  Z3Expr implies(const Z3Expr &o) const {
    if (ast_ == o.ast_ || isFalse() || o.isTrue())
      return Z3Expr(ctx_, Z3_mk_true(ctx_));
    if (isTrue())
      return o;
    if (o.isFalse())
      return lnot();
    return Z3Expr(ctx_, Z3_mk_implies(ctx_, ast_, o.ast_));
  }
  Z3Expr eq(const Z3Expr &o) const {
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
    return Z3Expr(ctx_, Z3_mk_eq(ctx_, ast_, o.ast_));
  }
  Z3Expr ne(const Z3Expr &o) const { return eq(o).lnot(); }

  // Bitvector ops (with lightweight O(1) constant and identity folding)
  Z3Expr bvadd(const Z3Expr &o) const {
    uint64_t a = 0, b = 0;
    bool ca = isBVNumeral(a), cb = o.isBVNumeral(b);
    if (cb && b == 0)
      return *this;
    if (ca && a == 0)
      return o;
    if (ca && cb) {
      unsigned bw = bvSize();
      if (bw <= 64)
        return mkBV(detail::maskBW(a + b, bw), bw);
    }
    return Z3Expr(ctx_, Z3_mk_bvadd(ctx_, ast_, o.ast_));
  }
  Z3Expr bvsub(const Z3Expr &o) const {
    if (ast_ == o.ast_)
      return mkBV(0, bvSize());
    uint64_t a = 0, b = 0;
    bool ca = isBVNumeral(a), cb = o.isBVNumeral(b);
    if (cb && b == 0)
      return *this;
    if (ca && cb) {
      unsigned bw = bvSize();
      if (bw <= 64)
        return mkBV(detail::maskBW(a - b, bw), bw);
    }
    return Z3Expr(ctx_, Z3_mk_bvsub(ctx_, ast_, o.ast_));
  }
  Z3Expr bvmul(const Z3Expr &o) const {
    uint64_t a = 0, b = 0;
    bool ca = isBVNumeral(a), cb = o.isBVNumeral(b);
    if ((ca && a == 0) || (cb && b == 0))
      return mkBV(0, bvSize());
    if (cb && b == 1)
      return *this;
    if (ca && a == 1)
      return o;
    if (ca && cb) {
      unsigned bw = bvSize();
      if (bw <= 64)
        return mkBV(detail::maskBW(a * b, bw), bw);
    }
    return Z3Expr(ctx_, Z3_mk_bvmul(ctx_, ast_, o.ast_));
  }
  Z3Expr bvneg() const {
    uint64_t a = 0;
    if (isBVNumeral(a)) {
      unsigned bw = bvSize();
      if (bw <= 64)
        return mkBV(detail::maskBW(0ULL - a, bw), bw);
    }
    return Z3Expr(ctx_, Z3_mk_bvneg(ctx_, ast_));
  }
  Z3Expr bvand(const Z3Expr &o) const {
    if (ast_ == o.ast_)
      return *this;
    uint64_t a = 0, b = 0;
    bool ca = isBVNumeral(a), cb = o.isBVNumeral(b);
    if ((ca && a == 0) || (cb && b == 0))
      return mkBV(0, bvSize());
    if (ca || cb) {
      unsigned bw = bvSize();
      if (bw <= 64) {
        uint64_t ones = detail::maskBW(~0ULL, bw);
        if (ca && a == ones)
          return o;
        if (cb && b == ones)
          return *this;
        if (ca && cb)
          return mkBV(a & b, bw);
      }
    }
    return Z3Expr(ctx_, Z3_mk_bvand(ctx_, ast_, o.ast_));
  }
  Z3Expr bvor(const Z3Expr &o) const {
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
        uint64_t ones = detail::maskBW(~0ULL, bw);
        if ((ca && a == ones) || (cb && b == ones))
          return mkBV(ones, bw);
        if (ca && cb)
          return mkBV(a | b, bw);
      }
    }
    return Z3Expr(ctx_, Z3_mk_bvor(ctx_, ast_, o.ast_));
  }
  Z3Expr bvxor(const Z3Expr &o) const {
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
        return mkBV(detail::maskBW(a ^ b, bw), bw);
    }
    return Z3Expr(ctx_, Z3_mk_bvxor(ctx_, ast_, o.ast_));
  }
  Z3Expr bvnot() const {
    uint64_t a = 0;
    if (isBVNumeral(a)) {
      unsigned bw = bvSize();
      if (bw <= 64)
        return mkBV(detail::maskBW(~a, bw), bw);
    }
    return Z3Expr(ctx_, Z3_mk_bvnot(ctx_, ast_));
  }
  Z3Expr bvshl(const Z3Expr &o) const { return Z3Expr(ctx_, Z3_mk_bvshl(ctx_, ast_, o.ast_)); }
  Z3Expr bvlshr(const Z3Expr &o) const { return Z3Expr(ctx_, Z3_mk_bvlshr(ctx_, ast_, o.ast_)); }
  Z3Expr bvashr(const Z3Expr &o) const { return Z3Expr(ctx_, Z3_mk_bvashr(ctx_, ast_, o.ast_)); }
  Z3Expr bvsdiv(const Z3Expr &o) const { return Z3Expr(ctx_, Z3_mk_bvsdiv(ctx_, ast_, o.ast_)); }
  Z3Expr bvudiv(const Z3Expr &o) const {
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
  Z3Expr bvsrem(const Z3Expr &o) const { return Z3Expr(ctx_, Z3_mk_bvsrem(ctx_, ast_, o.ast_)); }
  Z3Expr bvurem(const Z3Expr &o) const {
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

  Z3Expr bvslt(const Z3Expr &o) const {
    if (ast_ == o.ast_)
      return Z3Expr(ctx_, Z3_mk_false(ctx_));
    uint64_t a = 0, b = 0;
    if (isBVNumeral(a) && o.isBVNumeral(b)) {
      unsigned bw = bvSize();
      if (bw <= 64)
        return Z3Expr(ctx_, detail::sextBW(a, bw) < detail::sextBW(b, bw) ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
    }
    return Z3Expr(ctx_, Z3_mk_bvslt(ctx_, ast_, o.ast_));
  }
  Z3Expr bvsle(const Z3Expr &o) const {
    if (ast_ == o.ast_)
      return Z3Expr(ctx_, Z3_mk_true(ctx_));
    uint64_t a = 0, b = 0;
    if (isBVNumeral(a) && o.isBVNumeral(b)) {
      unsigned bw = bvSize();
      if (bw <= 64)
        return Z3Expr(ctx_, detail::sextBW(a, bw) <= detail::sextBW(b, bw) ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
    }
    return Z3Expr(ctx_, Z3_mk_bvsle(ctx_, ast_, o.ast_));
  }
  Z3Expr bvsgt(const Z3Expr &o) const {
    if (ast_ == o.ast_)
      return Z3Expr(ctx_, Z3_mk_false(ctx_));
    uint64_t a = 0, b = 0;
    if (isBVNumeral(a) && o.isBVNumeral(b)) {
      unsigned bw = bvSize();
      if (bw <= 64)
        return Z3Expr(ctx_, detail::sextBW(a, bw) > detail::sextBW(b, bw) ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
    }
    return Z3Expr(ctx_, Z3_mk_bvsgt(ctx_, ast_, o.ast_));
  }
  Z3Expr bvsge(const Z3Expr &o) const {
    if (ast_ == o.ast_)
      return Z3Expr(ctx_, Z3_mk_true(ctx_));
    uint64_t a = 0, b = 0;
    if (isBVNumeral(a) && o.isBVNumeral(b)) {
      unsigned bw = bvSize();
      if (bw <= 64)
        return Z3Expr(ctx_, detail::sextBW(a, bw) >= detail::sextBW(b, bw) ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
    }
    return Z3Expr(ctx_, Z3_mk_bvsge(ctx_, ast_, o.ast_));
  }
  Z3Expr bvult(const Z3Expr &o) const {
    if (ast_ == o.ast_)
      return Z3Expr(ctx_, Z3_mk_false(ctx_));
    uint64_t a = 0, b = 0;
    if (isBVNumeral(a) && o.isBVNumeral(b) && bvSize() <= 64)
      return Z3Expr(ctx_, a < b ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
    return Z3Expr(ctx_, Z3_mk_bvult(ctx_, ast_, o.ast_));
  }
  Z3Expr bvule(const Z3Expr &o) const {
    if (ast_ == o.ast_)
      return Z3Expr(ctx_, Z3_mk_true(ctx_));
    uint64_t a = 0, b = 0;
    if (isBVNumeral(a) && o.isBVNumeral(b) && bvSize() <= 64)
      return Z3Expr(ctx_, a <= b ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
    return Z3Expr(ctx_, Z3_mk_bvule(ctx_, ast_, o.ast_));
  }
  Z3Expr bvugt(const Z3Expr &o) const {
    if (ast_ == o.ast_)
      return Z3Expr(ctx_, Z3_mk_false(ctx_));
    uint64_t a = 0, b = 0;
    if (isBVNumeral(a) && o.isBVNumeral(b) && bvSize() <= 64)
      return Z3Expr(ctx_, a > b ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
    return Z3Expr(ctx_, Z3_mk_bvugt(ctx_, ast_, o.ast_));
  }
  Z3Expr bvuge(const Z3Expr &o) const {
    if (ast_ == o.ast_)
      return Z3Expr(ctx_, Z3_mk_true(ctx_));
    uint64_t a = 0, b = 0;
    if (isBVNumeral(a) && o.isBVNumeral(b) && bvSize() <= 64)
      return Z3Expr(ctx_, a >= b ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_));
    return Z3Expr(ctx_, Z3_mk_bvuge(ctx_, ast_, o.ast_));
  }

  Z3Expr bvaddNoOverflow(const Z3Expr &o, bool isSigned) const {
    return Z3Expr(ctx_, Z3_mk_bvadd_no_overflow(ctx_, ast_, o.ast_, isSigned));
  }
  Z3Expr bvaddNoUnderflow(const Z3Expr &o) const {
    return Z3Expr(ctx_, Z3_mk_bvadd_no_underflow(ctx_, ast_, o.ast_));
  }
  Z3Expr bvsubNoOverflow(const Z3Expr &o) const {
    return Z3Expr(ctx_, Z3_mk_bvsub_no_overflow(ctx_, ast_, o.ast_));
  }
  Z3Expr bvsubNoUnderflow(const Z3Expr &o, bool isSigned) const {
    return Z3Expr(ctx_, Z3_mk_bvsub_no_underflow(ctx_, ast_, o.ast_, isSigned));
  }
  Z3Expr bvmulNoOverflow(const Z3Expr &o, bool isSigned) const {
    return Z3Expr(ctx_, Z3_mk_bvmul_no_overflow(ctx_, ast_, o.ast_, isSigned));
  }
  Z3Expr bvmulNoUnderflow(const Z3Expr &o) const {
    return Z3Expr(ctx_, Z3_mk_bvmul_no_underflow(ctx_, ast_, o.ast_));
  }

  Z3Expr zext(unsigned extra) const {
    if (!extra)
      return *this;
    uint64_t a = 0;
    unsigned bw = bvSize();
    if (bw + extra <= 64 && isBVNumeral(a))
      return mkBV(a, bw + extra);
    return Z3Expr(ctx_, Z3_mk_zero_ext(ctx_, extra, ast_));
  }
  Z3Expr sext(unsigned extra) const {
    if (!extra)
      return *this;
    uint64_t a = 0;
    unsigned bw = bvSize();
    if (bw + extra <= 64 && isBVNumeral(a))
      return mkBV(detail::maskBW(static_cast<uint64_t>(detail::sextBW(a, bw)), bw + extra), bw + extra);
    return Z3Expr(ctx_, Z3_mk_sign_ext(ctx_, extra, ast_));
  }
  Z3Expr extract(unsigned hi, unsigned lo) const {
    unsigned bw = bvSize();
    if (lo == 0 && hi == bw - 1)
      return *this;
    uint64_t a = 0;
    if (bw <= 64 && isBVNumeral(a)) {
      unsigned outW = hi - lo + 1;
      return mkBV(detail::maskBW(a >> lo, outW), outW);
    }
    return Z3Expr(ctx_, Z3_mk_extract(ctx_, hi, lo, ast_));
  }
  Z3Expr concat(const Z3Expr &lo) const {
    uint64_t a = 0, b = 0;
    if (isBVNumeral(a) && lo.isBVNumeral(b)) {
      unsigned w1 = bvSize(), w2 = lo.bvSize();
      if (w1 + w2 <= 64)
        return mkBV((a << w2) | b, w1 + w2);
    }
    return Z3Expr(ctx_, Z3_mk_concat(ctx_, ast_, lo.ast_));
  }

  // Array ops
  Z3Expr select(const Z3Expr &idx) const {
    return Z3Expr(ctx_, Z3_mk_select(ctx_, ast_, idx.ast_));
  }
  Z3Expr store(const Z3Expr &idx, const Z3Expr &val) const {
    return Z3Expr(ctx_, Z3_mk_store(ctx_, ast_, idx.ast_, val.ast_));
  }

  // FP ops
  Z3Expr fpIsNaN() const { return Z3Expr(ctx_, Z3_mk_fpa_is_nan(ctx_, ast_)); }
  Z3Expr fpIsInf() const { return Z3Expr(ctx_, Z3_mk_fpa_is_infinite(ctx_, ast_)); }
  Z3Expr fpIsZero() const { return Z3Expr(ctx_, Z3_mk_fpa_is_zero(ctx_, ast_)); }
  Z3Expr fpIsNeg() const { return Z3Expr(ctx_, Z3_mk_fpa_is_negative(ctx_, ast_)); }
  Z3Expr fpIsPos() const { return Z3Expr(ctx_, Z3_mk_fpa_is_positive(ctx_, ast_)); }
  Z3Expr fpNeg() const { return Z3Expr(ctx_, Z3_mk_fpa_neg(ctx_, ast_)); }
  Z3Expr fpAbs() const { return Z3Expr(ctx_, Z3_mk_fpa_abs(ctx_, ast_)); }
  Z3Expr fpEq(const Z3Expr &o) const { return Z3Expr(ctx_, Z3_mk_fpa_eq(ctx_, ast_, o.ast_)); }
  Z3Expr fpLt(const Z3Expr &o) const { return Z3Expr(ctx_, Z3_mk_fpa_lt(ctx_, ast_, o.ast_)); }
  Z3Expr fpLeq(const Z3Expr &o) const { return Z3Expr(ctx_, Z3_mk_fpa_leq(ctx_, ast_, o.ast_)); }
  Z3Expr fpGt(const Z3Expr &o) const { return Z3Expr(ctx_, Z3_mk_fpa_gt(ctx_, ast_, o.ast_)); }
  Z3Expr fpGeq(const Z3Expr &o) const { return Z3Expr(ctx_, Z3_mk_fpa_geq(ctx_, ast_, o.ast_)); }
  Z3Expr fpRem(const Z3Expr &o) const { return Z3Expr(ctx_, Z3_mk_fpa_rem(ctx_, ast_, o.ast_)); }
  Z3Expr fpToIEEEBV() const { return Z3Expr(ctx_, Z3_mk_fpa_to_ieee_bv(ctx_, ast_)); }

private:
  Z3Expr mkBV(uint64_t v, unsigned bits) const {
    Z3Sort s(ctx_, Z3_mk_bv_sort(ctx_, bits));
    return Z3Expr(ctx_, Z3_mk_unsigned_int64(ctx_, v, s.raw()));
  }

  Z3_context ctx_ = nullptr;
  Z3_ast ast_ = nullptr;
};

class Z3Model {
public:
  Z3Model() = default;
  Z3Model(Z3_context c, Z3_model m) : ctx_(c), m_(m) {
    if (m_)
      Z3_model_inc_ref(ctx_, m_);
  }
  ~Z3Model() {
    if (m_)
      Z3_model_dec_ref(ctx_, m_);
  }
  Z3Model(const Z3Model &o) : ctx_(o.ctx_), m_(o.m_) {
    if (m_)
      Z3_model_inc_ref(ctx_, m_);
  }
  Z3Model &operator=(const Z3Model &o) {
    if (this != &o) {
      if (m_)
        Z3_model_dec_ref(ctx_, m_);
      ctx_ = o.ctx_;
      m_ = o.m_;
      if (m_)
        Z3_model_inc_ref(ctx_, m_);
    }
    return *this;
  }

  Z3Expr eval(const Z3Expr &e, bool completion = true) const {
    Z3_ast out = nullptr;
    if (Z3_model_eval(ctx_, m_, e.raw(), completion, &out) && out)
      return Z3Expr(ctx_, out);
    return e;
  }

private:
  Z3_context ctx_ = nullptr;
  Z3_model m_ = nullptr;
};

class Z3Ctx {
public:
  Z3Ctx() {
    Z3_config cfg = Z3_mk_config();
    ctx_ = Z3_mk_context(cfg);
    Z3_del_config(cfg);
  }
  ~Z3Ctx() {
    if (ctx_)
      Z3_del_context(ctx_);
  }
  Z3Ctx(const Z3Ctx &) = delete;
  Z3Ctx &operator=(const Z3Ctx &) = delete;

  Z3_context raw() const { return ctx_; }

  Z3Sort boolSort() const { return Z3Sort(ctx_, Z3_mk_bool_sort(ctx_)); }
  Z3Sort bvSort(unsigned bits) const { return Z3Sort(ctx_, Z3_mk_bv_sort(ctx_, bits)); }
  Z3Sort fpSort(unsigned ebits, unsigned sbits) const {
    return Z3Sort(ctx_, Z3_mk_fpa_sort(ctx_, ebits, sbits));
  }
  Z3Sort arraySort(const Z3Sort &dom, const Z3Sort &rng) const {
    return Z3Sort(ctx_, Z3_mk_array_sort(ctx_, dom.raw(), rng.raw()));
  }

  Z3Expr boolVal(bool v) const { return Z3Expr(ctx_, v ? Z3_mk_true(ctx_) : Z3_mk_false(ctx_)); }
  Z3Expr bvVal(uint64_t v, unsigned bits) const {
    return Z3Expr(ctx_, Z3_mk_unsigned_int64(ctx_, v, bvSort(bits).raw()));
  }
  Z3Expr bvValStr(const std::string &dec, unsigned bits) const {
    return Z3Expr(ctx_, Z3_mk_numeral(ctx_, dec.c_str(), bvSort(bits).raw()));
  }
  Z3Expr constVar(const std::string &name, const Z3Sort &s) const {
    Z3_symbol sym = Z3_mk_string_symbol(ctx_, name.c_str());
    return Z3Expr(ctx_, Z3_mk_const(ctx_, sym, s.raw()));
  }
  Z3Expr constArray(const Z3Sort &dom, const Z3Expr &val) const {
    return Z3Expr(ctx_, Z3_mk_const_array(ctx_, dom.raw(), val.raw()));
  }
  Z3Expr ite(const Z3Expr &c, const Z3Expr &t, const Z3Expr &f) const {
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
  Z3Expr mkAnd(const std::vector<Z3Expr> &xs) const {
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
  Z3Expr mkOr(const std::vector<Z3Expr> &xs) const {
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

  // Rounding modes & FP constructors
  Z3Expr rne() const { return Z3Expr(ctx_, Z3_mk_fpa_rne(ctx_)); }
  Z3Expr rtz() const { return Z3Expr(ctx_, Z3_mk_fpa_rtz(ctx_)); }
  Z3Expr rtp() const { return Z3Expr(ctx_, Z3_mk_fpa_rtp(ctx_)); }
  Z3Expr rtn() const { return Z3Expr(ctx_, Z3_mk_fpa_rtn(ctx_)); }
  Z3Expr rna() const { return Z3Expr(ctx_, Z3_mk_fpa_rna(ctx_)); }

  Z3Expr fpNaN(const Z3Sort &s) const { return Z3Expr(ctx_, Z3_mk_fpa_nan(ctx_, s.raw())); }
  Z3Expr fpZero(const Z3Sort &s, bool neg) const { return Z3Expr(ctx_, Z3_mk_fpa_zero(ctx_, s.raw(), neg)); }
  Z3Expr fpInf(const Z3Sort &s, bool neg) const { return Z3Expr(ctx_, Z3_mk_fpa_inf(ctx_, s.raw(), neg)); }
  Z3Expr fpFromBV(const Z3Expr &bv, const Z3Sort &s) const {
    return Z3Expr(ctx_, Z3_mk_fpa_to_fp_bv(ctx_, bv.raw(), s.raw()));
  }
  Z3Expr fpAdd(const Z3Expr &rm, const Z3Expr &a, const Z3Expr &b) const {
    return Z3Expr(ctx_, Z3_mk_fpa_add(ctx_, rm.raw(), a.raw(), b.raw()));
  }
  Z3Expr fpSub(const Z3Expr &rm, const Z3Expr &a, const Z3Expr &b) const {
    return Z3Expr(ctx_, Z3_mk_fpa_sub(ctx_, rm.raw(), a.raw(), b.raw()));
  }
  Z3Expr fpMul(const Z3Expr &rm, const Z3Expr &a, const Z3Expr &b) const {
    return Z3Expr(ctx_, Z3_mk_fpa_mul(ctx_, rm.raw(), a.raw(), b.raw()));
  }
  Z3Expr fpDiv(const Z3Expr &rm, const Z3Expr &a, const Z3Expr &b) const {
    return Z3Expr(ctx_, Z3_mk_fpa_div(ctx_, rm.raw(), a.raw(), b.raw()));
  }
  Z3Expr fpFMA(const Z3Expr &rm, const Z3Expr &a, const Z3Expr &b, const Z3Expr &c) const {
    return Z3Expr(ctx_, Z3_mk_fpa_fma(ctx_, rm.raw(), a.raw(), b.raw(), c.raw()));
  }
  Z3Expr fpSqrt(const Z3Expr &rm, const Z3Expr &a) const {
    return Z3Expr(ctx_, Z3_mk_fpa_sqrt(ctx_, rm.raw(), a.raw()));
  }
  Z3Expr fpRoundToIntegral(const Z3Expr &rm, const Z3Expr &a) const {
    return Z3Expr(ctx_, Z3_mk_fpa_round_to_integral(ctx_, rm.raw(), a.raw()));
  }
  Z3Expr fpToFP(const Z3Expr &rm, const Z3Expr &a, const Z3Sort &dst) const {
    return Z3Expr(ctx_, Z3_mk_fpa_to_fp_float(ctx_, rm.raw(), a.raw(), dst.raw()));
  }
  Z3Expr bvToFPSigned(const Z3Expr &rm, const Z3Expr &bv, const Z3Sort &dst) const {
    return Z3Expr(ctx_, Z3_mk_fpa_to_fp_signed(ctx_, rm.raw(), bv.raw(), dst.raw()));
  }
  Z3Expr bvToFPUnsigned(const Z3Expr &rm, const Z3Expr &bv, const Z3Sort &dst) const {
    return Z3Expr(ctx_, Z3_mk_fpa_to_fp_unsigned(ctx_, rm.raw(), bv.raw(), dst.raw()));
  }
  Z3Expr fpToSBV(const Z3Expr &rm, const Z3Expr &fp, unsigned bits) const {
    return Z3Expr(ctx_, Z3_mk_fpa_to_sbv(ctx_, rm.raw(), fp.raw(), bits));
  }
  Z3Expr fpToUBV(const Z3Expr &rm, const Z3Expr &fp, unsigned bits) const {
    return Z3Expr(ctx_, Z3_mk_fpa_to_ubv(ctx_, rm.raw(), fp.raw(), bits));
  }
  Z3Expr fpFromDouble(double v, const Z3Sort &s) const {
    return Z3Expr(ctx_, Z3_mk_fpa_numeral_double(ctx_, v, s.raw()));
  }

  Z3_func_decl mkFuncDecl(const std::string &name, const std::vector<Z3Sort> &dom, const Z3Sort &rng) const {
    std::vector<Z3_sort> ds;
    ds.reserve(dom.size());
    for (const auto &d : dom)
      ds.push_back(d.raw());
    Z3_symbol sym = Z3_mk_string_symbol(ctx_, name.c_str());
    return Z3_mk_func_decl(ctx_, sym, static_cast<unsigned>(ds.size()), ds.data(), rng.raw());
  }
  Z3Expr mkApp(Z3_func_decl f, const std::vector<Z3Expr> &args) const {
    std::vector<Z3_ast> as;
    as.reserve(args.size());
    for (const auto &a : args)
      as.push_back(a.raw());
    return Z3Expr(ctx_, Z3_mk_app(ctx_, f, static_cast<unsigned>(as.size()), as.data()));
  }

private:
  Z3_context ctx_ = nullptr;
};

class Z3Solver {
public:
  explicit Z3Solver(Z3Ctx &ctx, unsigned timeoutMs = 15000) : ctx_(ctx.raw()) {
    s_ = Z3_mk_solver(ctx_);
    Z3_solver_inc_ref(ctx_, s_);
    Z3_params p = Z3_mk_params(ctx_);
    Z3_params_inc_ref(ctx_, p);
    Z3_params_set_uint(ctx_, p, Z3_mk_string_symbol(ctx_, "timeout"), timeoutMs);
    Z3_solver_set_params(ctx_, s_, p);
    Z3_params_dec_ref(ctx_, p);
  }
  ~Z3Solver() {
    if (s_)
      Z3_solver_dec_ref(ctx_, s_);
  }

  void setTimeout(unsigned timeoutMs) {
    Z3_params p = Z3_mk_params(ctx_);
    Z3_params_inc_ref(ctx_, p);
    Z3_params_set_uint(ctx_, p, Z3_mk_string_symbol(ctx_, "timeout"), timeoutMs);
    Z3_solver_set_params(ctx_, s_, p);
    Z3_params_dec_ref(ctx_, p);
  }
  void push() { Z3_solver_push(ctx_, s_); }
  void pop() { Z3_solver_pop(ctx_, s_, 1); }
  void add(const Z3Expr &e) { Z3_solver_assert(ctx_, s_, e.raw()); }
  Z3_lbool check() { return Z3_solver_check(ctx_, s_); }
  Z3Model model() { return Z3Model(ctx_, Z3_solver_get_model(ctx_, s_)); }
  std::string reasonUnknown() { return Z3_solver_get_reason_unknown(ctx_, s_); }

private:
  Z3_context ctx_;
  Z3_solver s_;
};

} // namespace veriton
