#include "EvalRegistry.h"

#include "triton/Dialect/Triton/IR/Dialect.h"

#include <sstream>

using namespace mlir;

namespace veriton {

bool isSupportedEvalType(Type ty) {
  if (auto tdTy = dyn_cast<triton::TensorDescType>(ty)) {
    size_t n = 0;
    if (tdTy.getShape().empty() || !numelFromShapeChecked(tdTy.getShape(), n))
      return false;
    return isSupportedEvalType(tdTy.getSignlessBlockType().getElementType());
  }
  if (!isa<IntegerType, IndexType, FloatType, triton::PointerType, RankedTensorType>(ty))
    return false;
  if (auto st = dyn_cast<ShapedType>(ty)) {
    size_t n = 0;
    if (!numelFromShapeChecked(st.getShape(), n))
      return false;
  }
  Type ety = getElemType(ty);
  if (auto it = dyn_cast<IntegerType>(ety))
    return it.getWidth() >= 1 && it.getWidth() <= 64;
  if (isa<FloatType>(ety))
    return getMLIRFloatSemantics(ety) != nullptr;
  if (auto pt = dyn_cast<triton::PointerType>(ety)) {
    Type pty = pt.getPointeeType();
    if (isa<ShapedType, triton::TensorDescType>(pty))
      return false;
    return isSupportedEvalType(pty);
  }
  return isa<IndexType>(ety);
}

bool elemRefines(const CElem &src, const CElem &tgt, Type ty) {
  if (src.poison)
    return true;
  if (tgt.poison)
    return false;
  if (isa<FloatType>(ty)) {
    llvm::APFloat fa = toAPF(src.bits, ty);
    llvm::APFloat fb = toAPF(tgt.bits, ty);
    if (fa.isNaN() && fb.isNaN())
      return true;
    if (fa.isZero() && fb.isZero()) {
      if (src.anyZero)
        return true;
      if (tgt.anyZero)
        return false;
    }
    return src.bits == tgt.bits;
  }
  unsigned bw = mlirScalarBitWidth(ty);
  return maskU(src.bits, bw) == maskU(tgt.bits, bw);
}

static std::optional<CElem> parseAtom(llvm::StringRef raw, Type ty) {
  auto atom = parseScalarAtom(raw, ty);
  if (!atom)
    return std::nullopt;
  if (atom->isPoison)
    return CElem{true, 0};
  if (atom->bits.getBitWidth() > 64)
    return std::nullopt;
  return CElem{false, maskU(atom->bits.getZExtValue(), mlirScalarBitWidth(ty))};
}

std::optional<CTensor> parseArgTensor(const std::string &raw, Type ty, std::string *errOut) {
  auto sh = getShapeVec(ty);
  Type ety = getElemType(ty);
  size_t n = numelFromShape(sh);
  if (sh.empty()) {
    auto e = parseAtom(raw, ety);
    if (!e) {
      if (errOut)
        *errOut = "Invalid scalar argument value: " + raw;
      return std::nullopt;
    }
    return CTensor{sh, ety, {*e}};
  }
  std::vector<std::string> toks;
  bool isSplat = false, hasEllipsis = false;
  if (!splitTensorArgTokens(raw, /*allowBracketList=*/true, toks, isSplat, hasEllipsis, errOut))
    return std::nullopt;
  CTensor out{sh, ety, {}};
  if (isSplat) {
    auto e = parseAtom(toks[0], ety);
    if (!e) {
      if (errOut)
        *errOut = "Invalid tensor argument value: " + raw;
      return std::nullopt;
    }
    out.elems.assign(n, *e);
    return out;
  }
  if (toks.size() > n || (!hasEllipsis && toks.size() != n)) {
    if (errOut)
      *errOut = "Tensor argument length " + std::to_string(toks.size()) +
                " does not match expected " + std::to_string(n);
    return std::nullopt;
  }
  out.elems.reserve(n);
  for (const std::string &tok : toks) {
    auto e = parseAtom(tok, ety);
    if (!e) {
      if (errOut)
        *errOut = "Invalid tensor element value: " + tok;
      return std::nullopt;
    }
    out.elems.push_back(*e);
  }
  while (out.elems.size() < n)
    out.elems.push_back(CElem{false, 0});
  return out;
}

uint8_t EvalState::initByte(uint64_t a) {
  uint64_t h = a * 0x9e3779b97f4a7c15ULL;
  return static_cast<uint8_t>((h >> 24) ^ (h >> 8) ^ 0x5A);
}

void EvalState::setUB(const std::string &why) {
  if (!ub) {
    ub = true;
    ubReason = why;
  }
}

CElem EvalState::loadBytes(uint64_t addr, unsigned nb, Type ety) {
  checkPendingGlobalWriteHazard(addr, nb);
  uint64_t raw = 0;
  bool anyPoison = false;
  for (unsigned k = 0; k < nb; ++k) {
    uint64_t a = addr + k;
    readAddrs.insert(a);
    auto it = mem.find(a);
    uint8_t b = (it != mem.end()) ? it->second.second : initByte(a);
    if (it != mem.end() && it->second.first)
      anyPoison = true;
    raw |= static_cast<uint64_t>(b) << (8 * k);
  }
  if (anyPoison)
    return CElem{true, 0};
  return CElem{false, maskU(raw, mlirScalarBitWidth(ety))};
}

CElem EvalState::loadVolatileBytes(uint64_t addr, unsigned nb, Type ety) {
  checkPendingGlobalWriteHazard(addr, nb);
  for (unsigned k = 0; k < nb; ++k)
    readAddrs.insert(addr + k);
  size_t seqIdx = volEvents.size();
  volEvents.push_back(CVolEvent{addr, nb});
  uint64_t h = (seqIdx + 1) * 0x9e3779b97f4a7c15ULL ^ (addr * 0xbf58476d1ce4e5b9ULL);
  return CElem{false, maskU(h, mlirScalarBitWidth(ety))};
}

void EvalState::storeBytes(uint64_t addr, const CElem &e, Type ety, uint32_t skipTmaOpId) {
  if (e.anyZero)
    approxHit = true;
  unsigned nb = mlirScalarByteWidth(ety);
  checkPendingGlobalWriteHazard(addr, nb, skipTmaOpId);
  checkPendingGlobalReadHazard(addr, nb);
  uint64_t raw = maskU(e.bits, mlirScalarBitWidth(ety));
  for (unsigned k = 0; k < nb; ++k) {
    uint64_t a = addr + k;
    writeAddrs.insert(a);
    mem[a] = {e.poison, static_cast<uint8_t>((raw >> (8 * k)) & 0xFF)};
  }
}

bool EvalState::hasPendingWrite(int bid, bool ignoreTcGen5) const {
  for (const auto &c : curAsync)
    if (c.bufId == bid)
      return true;
  for (const auto &g : pendingAsync)
    for (const auto &c : g)
      if (c.bufId == bid)
        return true;
  for (const auto &bw : barrierPendingWrites)
    if (bw.dstBufId == bid && (!ignoreTcGen5 || !bw.isTcGen5))
      return true;
  if (!ignoreTcGen5) {
    for (const auto &tc : uncommittedTcGen5)
      if (tc.dBufId == bid)
        return true;
  }
  return false;
}

bool EvalState::hasPendingWrite(int bid, llvm::ArrayRef<int64_t> idxs, bool ignoreTcGen5) const {
  for (const auto &c : curAsync)
    if (c.bufId == bid && sortedInt64Overlap(c.idxs, idxs))
      return true;
  for (const auto &g : pendingAsync)
    for (const auto &c : g)
      if (c.bufId == bid && sortedInt64Overlap(c.idxs, idxs))
        return true;
  for (const auto &bw : barrierPendingWrites)
    if (bw.dstBufId == bid && (!ignoreTcGen5 || !bw.isTcGen5) && sortedInt64Overlap(bw.idxs, idxs))
      return true;
  if (!ignoreTcGen5) {
    for (const auto &tc : uncommittedTcGen5)
      if (tc.dBufId == bid && sortedInt64Overlap(tc.dIdxs, idxs))
        return true;
  }
  return false;
}

std::optional<std::vector<int64_t>> resolveMD(const CMemDesc &md) {
  size_t n = numelFromShape(md.shape);
  size_t br = md.baseShape.size();
  if (md.prefix.size() + md.shape.size() != br)
    return std::nullopt;
  if (!md.perm.empty() && md.perm.size() != md.shape.size())
    return std::nullopt;
  auto strides = computeRowMajorStrides(md.baseShape);
  std::vector<int64_t> out;
  out.reserve(n);
  llvm::SmallVector<int64_t, 4> vc;
  for (size_t vf = 0; vf < n; ++vf) {
    coordsFromFlat(vf, md.shape, vc);
    if (!md.perm.empty()) {
      llvm::SmallVector<int64_t, 4> inv(vc.size(), 0);
      for (size_t od = 0; od < md.perm.size(); ++od)
        inv[md.perm[od]] = vc[od];
      vc = inv;
    }
    std::vector<int64_t> full = md.prefix;
    for (size_t d = 0; d < vc.size(); ++d) {
      int64_t off = (d < md.offsets.size()) ? md.offsets[d] : 0;
      full.push_back(vc[d] + off);
    }
    bool oob = false;
    int64_t idx = 0;
    for (size_t d = 0; d < br; ++d) {
      if (full[d] < 0 || full[d] >= md.baseShape[d]) {
        oob = true;
        break;
      }
      idx += full[d] * static_cast<int64_t>(strides[d]);
    }
    out.push_back(oob ? -1 : idx);
  }
  return out;
}

EvalOpRegistry::EvalOpRegistry() {
  registerArithIntEvalOps(*this);
  registerArithFpCastEvalOps(*this);
  registerMathEvalOps(*this);
  registerTritonElemShapeEvalOps(*this);
  registerTritonReduceDotEvalOps(*this);
  registerTritonMemDescEvalOps(*this);
  registerGpuEvalOps(*this);
  registerNvidiaAsyncEvalOps(*this);
  registerControlFlowEvalOps(*this);
}

const EvalOpRegistry &EvalOpRegistry::instance() {
  static const EvalOpRegistry reg;
  return reg;
}

std::vector<std::string> EvalOpRegistry::supportedOps() const {
  std::vector<std::string> ops;
  ops.reserve(handlers_.size() + terminators_.size());
  for (const auto &kv : handlers_)
    ops.push_back(kv.getKey().str());
  for (const auto &kv : terminators_)
    if (!handlers_.count(kv.getKey()))
      ops.push_back(kv.getKey().str());
  std::sort(ops.begin(), ops.end());
  return ops;
}

std::vector<std::string> getSupportedEvalOps() { return EvalOpRegistry::instance().supportedOps(); }

} // namespace veriton
