#pragma once

// Bit-exact OCP FP8 E4M3FN (mlir::Float8E4M3FNType) encoding in Z3.
//
// Unlike IEEE-754 floating-point sorts in Z3 (where exponent 0b1111 is reserved
// for +/-Inf and NaN), OCP E4M3FN has NO infinities: exponent 0b1111 with
// mantissa 0..6 encodes finite values +/-256..+/-448, and only 0x7F / 0xFF
// (S.1111.111) encode NaN. We therefore represent f8E4M3FN values as bv(8) and
// perform bit-exact, zero-double-rounding conversions to/from IEEE FP sorts
// matching llvm::APFloat::Float8E4M3FN().

#include "veriton/Memory.h"

#include "mlir/IR/BuiltinTypes.h"

namespace veriton {

inline bool isFP8E4M3FN(mlir::Type ty) { return mlir::isa<mlir::Float8E4M3FNType>(ty); }

inline Z3Expr fp8E4M3FNIsNaN(Z3Ctx &ctx, const Z3Expr &bv8) {
  return bv8.extract(6, 0).eq(ctx.bvVal(0x7F, 7));
}

inline Z3Expr fp8E4M3FNIsZero(Z3Ctx &ctx, const Z3Expr &bv8) {
  return bv8.extract(6, 0).eq(ctx.bvVal(0, 7));
}

inline Z3Expr fp8E4M3FNIsNeg(Z3Ctx &ctx, const Z3Expr &bv8) {
  return bv8.extract(7, 7).eq(ctx.bvVal(1, 1));
}

inline Z3Expr fp8E4M3FNEqual(Z3Ctx &ctx, const Z3Expr &a, const Z3Expr &b) {
  return a.eq(b).lor(fp8E4M3FNIsNaN(ctx, a).land(fp8E4M3FNIsNaN(ctx, b)));
}

inline Z3Expr fpRefinesWithAnyZero(Z3Ctx &ctx, const Elem &src, const Elem &tgt,
                                   const Z3Expr &exactEq, const Z3Expr &srcIsZero,
                                   const Z3Expr &tgtIsZero) {
  if (!src.anyZero && !tgt.anyZero)
    return exactEq;
  Z3Expr srcAZ = elemAnyZero(ctx, src);
  Z3Expr tgtAZ = elemAnyZero(ctx, tgt);
  Z3Expr zeroAnyOk = srcAZ.land(srcIsZero).land(tgtIsZero);
  Z3Expr tgtExactOk = exactEq.land(tgtAZ.land(tgtIsZero).lnot());
  return zeroAnyOk.lor(tgtExactOk);
}

inline Z3Expr fp8E4M3FNRefines(Z3Ctx &ctx, const Elem &src, const Elem &tgt) {
  return fpRefinesWithAnyZero(ctx, src, tgt, fp8E4M3FNEqual(ctx, src.val, tgt.val),
                              fp8E4M3FNIsZero(ctx, src.val), fp8E4M3FNIsZero(ctx, tgt.val));
}

// Exact lossless upcast from OCP f8E4M3FN (bv8) to IEEE f16 (fpSort(5, 11)).
// Every finite f8E4M3FN value (including subnormals 2^-9..7*2^-9 and
// exponent-15 normals 256..448) is exactly representable as a normal f16.
inline Z3Expr fp8E4M3FNToF16(Z3Ctx &ctx, const Z3Expr &bv8) {
  Z3Sort f16 = ctx.fpSort(5, 11);
  Z3Expr s = bv8.extract(7, 7);
  Z3Expr e = bv8.extract(6, 3);
  Z3Expr m = bv8.extract(2, 0);
  Z3Expr isNaN = fp8E4M3FNIsNaN(ctx, bv8);
  Z3Expr isSub = e.eq(ctx.bvVal(0, 4));

  Z3Expr normExp = e.zext(1).bvadd(ctx.bvVal(8, 5));
  Z3Expr normBits = s.concat(normExp).concat(m).concat(ctx.bvVal(0, 7));

  Z3Expr subMag = ctx.ite(m.extract(2, 2).eq(ctx.bvVal(1, 1)),
                          ctx.bvVal(8, 5).concat(m.extract(1, 0)).concat(ctx.bvVal(0, 8)),
                          ctx.ite(m.extract(1, 1).eq(ctx.bvVal(1, 1)),
                                  ctx.bvVal(7, 5).concat(m.extract(0, 0)).concat(ctx.bvVal(0, 9)),
                                  ctx.ite(m.extract(0, 0).eq(ctx.bvVal(1, 1)),
                                          ctx.bvVal(0x1800, 15), ctx.bvVal(0, 15))));
  Z3Expr subBits = s.concat(subMag);

  Z3Expr finFP = ctx.fpFromBV(ctx.ite(isSub, subBits, normBits), f16);
  return ctx.ite(isNaN, ctx.fpNaN(f16), finFP);
}

inline Z3Expr fp8E4M3FNToSort(Z3Ctx &ctx, const Z3Expr &rm, const Z3Expr &bv8,
                              const Z3Sort &dstSort) {
  Z3Expr h = fp8E4M3FNToF16(ctx, bv8);
  return (h.sort() == dstSort) ? h : ctx.fpToFP(rm, h, dstSort);
}

// Single-rounding, bit-exact conversion from any IEEE FP sort to OCP f8E4M3FN
// (bv8), matching llvm::APFloat::Float8E4M3FN() across all rounding modes:
//   - |x| < 2^-6: scale by exact 2^9, roundToIntegral(rm) into {0..8}, pack.
//   - |x| >= 2^-6: round directly to IEEE fpSort(5, 4) (same 3-bit mantissa,
//     covering 2^-6..480 as normal numbers -> exact tie-to-even at 464.0).
//   - Nonfinite (NaN / +/-Inf) -> 0x7F; finite overflow (>448 after rounding)
//     -> +/-448.0 (0x7E/0xFE) under RTZ, or NaN (0x7F) under RNE.
enum class FP8OverflowMode { NaN, SatBoth, SatPosOnly, SatNegOnly };

inline Z3Expr fpToFP8E4M3FN(Z3Ctx &ctx, const Z3Expr &rm, const Z3Expr &x,
                            FP8OverflowMode ovMode = FP8OverflowMode::NaN) {
  Z3Sort sSort = x.sort();
  Z3Expr signBit = ctx.ite(x.fpIsNeg(), ctx.bvVal(1, 1), ctx.bvVal(0, 1));
  Z3Expr nanRes = ctx.bvVal(0x7F, 8);

  // Subnormal & zero range: |x| < 2^-6 = 0.015625
  Z3Expr minNorm = ctx.fpFromDouble(0.015625, sSort);
  Z3Expr isSmall = x.fpAbs().fpLt(minNorm);
  Z3Expr scaled = ctx.fpMul(ctx.rne(), x, ctx.fpFromDouble(512.0, sSort));
  Z3Expr ri = ctx.fpRoundToIntegral(rm, scaled);
  Z3Expr k4 = ctx.fpToUBV(ctx.rtz(), ri.fpAbs(), 4); // exact integer in 0..8
  // k=0..7 -> exp=0, man=k; k=8 -> exp=1, man=0 (0x08 = 2^-6).
  Z3Expr subRes = signBit.concat(ctx.bvVal(0, 3)).concat(k4);

  // Normal range: direct single rounding to fpSort(5, 4) (bias 15, 3-bit mantissa)
  Z3Sort fp54 = ctx.fpSort(5, 4);
  Z3Expr y = ctx.fpToFP(rm, x, fp54);
  Z3Expr yIsInf = y.fpIsInf();
  Z3Expr ySafe = ctx.ite(y.fpIsNaN().lor(yIsInf), ctx.fpZero(fp54, false), y);
  Z3Expr yBV = ySafe.fpToIEEEBV();
  Z3Expr e5 = yBV.extract(7, 3);
  Z3Expr m3 = yBV.extract(2, 0);
  Z3Expr overflow = yIsInf.lor(e5.bvugt(ctx.bvVal(23, 5)))
                        .lor(e5.eq(ctx.bvVal(23, 5)).land(m3.eq(ctx.bvVal(7, 3))));
  Z3Expr e4 = e5.bvsub(ctx.bvVal(8, 5)).extract(3, 0);
  Z3Expr normRes = signBit.concat(e4).concat(m3);
  Z3Expr satMax = signBit.concat(ctx.bvVal(0x7E, 7));
  Z3Expr overRes = nanRes;
  switch (ovMode) {
  case FP8OverflowMode::NaN:
    overRes = nanRes;
    break;
  case FP8OverflowMode::SatBoth:
    overRes = satMax;
    break;
  case FP8OverflowMode::SatPosOnly:
    overRes = ctx.ite(x.fpIsNeg(), nanRes, satMax);
    break;
  case FP8OverflowMode::SatNegOnly:
    overRes = ctx.ite(x.fpIsNeg(), satMax, nanRes);
    break;
  }

  Z3Expr finRes = ctx.ite(isSmall, subRes, ctx.ite(overflow, overRes, normRes));
  return ctx.ite(x.fpIsNaN().lor(x.fpIsInf()), nanRes, finRes);
}

} // namespace veriton
