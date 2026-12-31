#pragma once

#include "../EvalDetail.h"

namespace veriton {

inline CElem makeDescPadElem(const CTensorDesc &td, mlir::Type ety) {
  if (td.padNaN && mlir::isa<mlir::FloatType>(ety))
    return {false, fromAPF(llvm::APFloat::getNaN(fpSem(ety)))};
  return {false, 0};
}

template <typename Fn>
inline bool forEachDescElem(EvalContext &ec, const CTensorDesc &td,
                            llvm::ArrayRef<int64_t> accessShape, mlir::ValueRange indices,
                            mlir::Type elemTy, llvm::StringRef opKind, llvm::StringRef tag,
                            Fn &&onElem) {
  if (!isValidRankReducedDescShape(accessShape, td.blockShape)) {
    ec.st.err = ("Invalid tensor descriptor " + opKind + " block shape").str();
    return false;
  }
  const auto &fullBsh = td.blockShape;
  unsigned nb = mlirScalarByteWidth(elemTy);
  size_t rank = fullBsh.size(), n = numelFromShape(fullBsh);
  if (rank == 0 || indices.size() != rank || td.shape.size() != rank || td.strides.size() != rank) {
    ec.st.err = "Invalid tensor descriptor rank or index count";
    return false;
  }
  std::vector<int64_t> idx64(rank), shape64(rank);
  for (size_t d = 0; d < rank; ++d) {
    CElem ie = std::get<CTensor>(ec.env[indices[d]]).elems[0];
    if (ie.poison || td.shape[d].poison) {
      ec.st.setUB((tag + " poison index/shape").str());
      return true;
    }
    idx64[d] = toS(ie.bits, 32);
    shape64[d] = static_cast<int64_t>(maskU(td.shape[d].bits, 32));
  }
  llvm::SmallVector<int64_t, 4> coords;
  for (size_t f = 0; f < n; ++f) {
    coordsFromFlat(f, fullBsh, coords);
    bool inB = true, strideBad = td.base.poison;
    uint64_t tot = 0;
    for (size_t d = 0; d < rank; ++d) {
      int64_t off = idx64[d] + coords[d];
      if (off < 0 || off >= shape64[d])
        inB = false;
      if (td.strides[d].poison)
        strideBad = true;
      tot += static_cast<uint64_t>(off) * td.strides[d].bits;
    }
    if (!inB) {
      onElem(f, false, 0);
      continue;
    }
    if (strideBad) {
      ec.st.setUB((tag + " poison base/stride").str());
      return true;
    }
    onElem(f, true, td.base.bits + tot * nb);
  }
  return true;
}

} // namespace veriton
