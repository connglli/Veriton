#pragma once

#include "../SemanticsDetail.h"

namespace veriton {

inline Elem makeDescPadElem(ExecContext &ec, const TensorDescVal &td, mlir::Type ety) {
  Z3Ctx &ctx = ec.ctx();
  bool needRB =
      ec.st.shared().mem.trackFPRawBits && mlir::isa<mlir::FloatType>(ety) && !isFP8E4M3FN(ety);
  std::optional<Z3Expr> zeroRB;
  if (needRB)
    zeroRB = ctx.bvVal(0, mlirScalarBitWidth(ety));
  Elem zeroElem{defaultScalarVal(ctx, ety, ec.st.mem.ptrBits()), ctx.boolVal(true), zeroRB,
                std::nullopt};
  if (auto ft = mlir::dyn_cast<mlir::FloatType>(ety); ft && !td.padNaN.isFalse()) {
    llvm::APFloat nanF = llvm::APFloat::getNaN(ft.getFloatSemantics());
    std::optional<Z3Expr> nanRB;
    if (needRB)
      nanRB = apIntToBV(ctx, nanF.bitcastToAPInt());
    Elem nanElem{apFloatToFP(ctx, nanF, ety), ctx.boolVal(true), nanRB, std::nullopt};
    return td.padNaN.isTrue() ? nanElem : iteElem(ctx, td.padNaN, nanElem, zeroElem);
  }
  return zeroElem;
}

template <typename Fn>
inline bool forEachDescElemActive(ExecContext &ec, const TensorDescVal &td,
                                  mlir::ValueRange indices, llvm::ArrayRef<int64_t> bsh,
                                  mlir::Type ety, const Z3Expr &opActive, Fn &&fn) {
  Z3Ctx &ctx = ec.ctx();
  unsigned nbytes = mlirScalarByteWidth(ety);
  unsigned ptrBits = ec.st.mem.ptrBits();
  size_t rank = bsh.size(), numel = numelFromShape(bsh);
  if (rank == 0 || indices.size() != rank || td.shape.size() != rank || td.strides.size() != rank) {
    ec.st.errorMsg = "Invalid tensor descriptor rank or index count";
    return false;
  }

  std::vector<Elem> idxElems;
  idxElems.reserve(rank);
  for (mlir::Value iv : indices)
    idxElems.push_back(std::get<TensorVal>(ec.env[iv]).elems[0]);

  Z3Expr zero64 = ctx.bvVal(0, 64), elemBytes64 = ctx.bvVal(nbytes, 64);
  Z3Expr metaOk = ctx.boolVal(true), strideOk = td.base.np;
  std::vector<Z3Expr> idx64, shape64;
  idx64.reserve(rank);
  shape64.reserve(rank);
  for (size_t d = 0; d < rank; ++d) {
    metaOk = metaOk.land(idxElems[d].np).land(td.shape[d].np);
    strideOk = strideOk.land(td.strides[d].np);
    idx64.push_back(idxElems[d].val.sextOrTrunc(64));
    shape64.push_back(td.shape[d].val.zextOrTrunc(64));
  }
  ec.st.addUB(opActive.land(metaOk.lnot()));

  std::vector<std::vector<Z3Expr>> dimInBounds(rank);
  std::vector<std::vector<Z3Expr>> dimTerm(rank);
  for (size_t d = 0; d < rank; ++d) {
    dimInBounds[d].reserve(static_cast<size_t>(bsh[d]));
    dimTerm[d].reserve(static_cast<size_t>(bsh[d]));
    for (int64_t c = 0; c < bsh[d]; ++c) {
      Z3Expr off = idx64[d].bvadd(ctx.bvVal(static_cast<uint64_t>(c), 64));
      dimInBounds[d].push_back(off.bvsge(zero64).land(off.bvslt(shape64[d])));
      dimTerm[d].push_back(off.bvmul(td.strides[d].val));
    }
  }

  llvm::SmallVector<int64_t, 4> coords;
  for (size_t f = 0; f < numel; ++f) {
    coordsFromFlat(f, bsh, coords);
    Z3Expr inBounds = dimInBounds[0][static_cast<size_t>(coords[0])];
    Z3Expr totalOff64 = dimTerm[0][static_cast<size_t>(coords[0])];
    for (size_t d = 1; d < rank; ++d) {
      size_t c = static_cast<size_t>(coords[d]);
      inBounds = inBounds.land(dimInBounds[d][c]);
      totalOff64 = totalOff64.bvadd(dimTerm[d][c]);
    }
    Z3Expr byteOff = totalOff64.bvmul(elemBytes64).zextOrTrunc(ptrBits);
    Z3Expr active = opActive.land(inBounds);
    ec.st.addUB(active.land(strideOk.lnot()));
    fn(f, td.base.val.bvadd(byteOff), inBounds, active);
  }
  return true;
}

} // namespace veriton
