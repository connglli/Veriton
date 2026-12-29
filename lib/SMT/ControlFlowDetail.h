#pragma once

#include "veriton/Semantics.h"

namespace veriton {

inline bool sameElem(const Elem &a, const Elem &b) {
  return a.val.raw() == b.val.raw() && a.np.raw() == b.np.raw() &&
         ((!a.rawBits && !b.rawBits) ||
          (a.rawBits && b.rawBits && a.rawBits->raw() == b.rawBits->raw())) &&
         ((!a.anyZero && !b.anyZero) ||
          (a.anyZero && b.anyZero && a.anyZero->raw() == b.anyZero->raw()));
}

inline bool sameSymIdx(const SymIdx &a, const SymIdx &b) {
  if (a.isStatic != b.isStatic)
    return false;
  return a.isStatic ? (a.staticVal == b.staticVal) : (a.symVal.raw() == b.symVal.raw());
}

inline bool sameSymVal(const SymVal &a, const SymVal &b) {
  if (a.index() != b.index())
    return false;
  if (std::holds_alternative<TensorVal>(a)) {
    const auto &ta = std::get<TensorVal>(a);
    const auto &tb = std::get<TensorVal>(b);
    if (ta.numel() != tb.numel() || ta.shape != tb.shape)
      return false;
    for (size_t i = 0; i < ta.numel(); ++i)
      if (!sameElem(ta.elems[i], tb.elems[i]))
        return false;
    return true;
  }
  if (std::holds_alternative<MemDescVal>(a)) {
    const auto &ma = std::get<MemDescVal>(a);
    const auto &mb = std::get<MemDescVal>(b);
    if (ma.bufId != mb.bufId || ma.shape != mb.shape || ma.baseShape != mb.baseShape ||
        ma.perm != mb.perm || ma.prefixIndices.size() != mb.prefixIndices.size() ||
        ma.subviewOffsets.size() != mb.subviewOffsets.size())
      return false;
    for (size_t i = 0; i < ma.prefixIndices.size(); ++i)
      if (!sameSymIdx(ma.prefixIndices[i], mb.prefixIndices[i]))
        return false;
    for (size_t i = 0; i < ma.subviewOffsets.size(); ++i)
      if (!sameSymIdx(ma.subviewOffsets[i], mb.subviewOffsets[i]))
        return false;
    if ((!ma.np && mb.np) || (ma.np && !mb.np) || (ma.np && mb.np && ma.np->raw() != mb.np->raw()))
      return false;
    return true;
  }
  if (std::holds_alternative<BufferDescVal>(a)) {
    const auto &ba = std::get<BufferDescVal>(a);
    const auto &bb = std::get<BufferDescVal>(b);
    return sameElem(ba.base, bb.base) && sameElem(ba.numRecords, bb.numRecords);
  }
  if (std::holds_alternative<TensorDescVal>(a)) {
    const auto &da = std::get<TensorDescVal>(a);
    const auto &db = std::get<TensorDescVal>(b);
    if (!sameElem(da.base, db.base) || da.shape.size() != db.shape.size() ||
        da.strides.size() != db.strides.size() || da.blockShape != db.blockShape ||
        da.padNaN.raw() != db.padNaN.raw())
      return false;
    for (size_t i = 0; i < da.shape.size(); ++i)
      if (!sameElem(da.shape[i], db.shape[i]))
        return false;
    for (size_t i = 0; i < da.strides.size(); ++i)
      if (!sameElem(da.strides[i], db.strides[i]))
        return false;
    return true;
  }
  return true; // AsyncTokenVal
}

} // namespace veriton
