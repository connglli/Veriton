#include "EvalRegistry.h"

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/Support/Error.h"

#include <algorithm>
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
    return isa<Float16Type, BFloat16Type, Float32Type, Float64Type, Float8E5M2Type,
               Float8E4M3FNType>(ety);
  if (auto pt = dyn_cast<triton::PointerType>(ety)) {
    Type pty = pt.getPointeeType();
    if (isa<ShapedType, triton::TensorDescType>(pty))
      return false;
    return isSupportedEvalType(pty);
  }
  return isa<IndexType>(ety);
}

bool elemEqual(const CElem &a, const CElem &b, Type ty) {
  if (a.poison || b.poison)
    return a.poison && b.poison;
  if (isa<FloatType>(ty)) {
    llvm::APFloat fa = toAPF(a.bits, ty);
    llvm::APFloat fb = toAPF(b.bits, ty);
    if (fa.isNaN() && fb.isNaN())
      return true;
    return a.bits == b.bits;
  }
  return maskU(a.bits, mlirScalarBitWidth(ty)) == maskU(b.bits, mlirScalarBitWidth(ty));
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
  return elemEqual(src, tgt, ty);
}

std::string fmtEvalElem(const CElem &e, Type ty) {
  if (e.poison)
    return "poison";
  std::ostringstream oss;
  if (isa<FloatType>(ty)) {
    llvm::APFloat f = toAPF(e.bits, ty);
    llvm::SmallVector<char, 32> s;
    f.toString(s);
    oss << std::string(s.data(), s.size()) << " (0x" << std::hex << e.bits << ")";
  } else {
    oss << "0x" << std::hex << maskU(e.bits, mlirScalarBitWidth(ty));
  }
  return oss.str();
}

static std::optional<CElem> parseAtom(std::string s, Type ty) {
  auto trim = [](std::string x) {
    size_t a = x.find_first_not_of(" \t\r\n");
    size_t b = x.find_last_not_of(" \t\r\n");
    return (a == std::string::npos) ? "" : x.substr(a, b - a + 1);
  };
  s = trim(s);
  if (s.empty())
    return std::nullopt;
  if (s == "poison")
    return CElem{true, 0};
  unsigned bw = mlirScalarBitWidth(ty);
  uint64_t uval = 0;
  if (s.rfind("#x", 0) == 0 || s.rfind("0x", 0) == 0 || s.rfind("0X", 0) == 0) {
    if (!parseU64(llvm::StringRef(s).substr(2), uval, 16))
      return std::nullopt;
    return CElem{false, maskU(uval, bw)};
  }
  if (s.rfind("#b", 0) == 0 || s.rfind("0b", 0) == 0) {
    if (!parseU64(llvm::StringRef(s).substr(2), uval, 2))
      return std::nullopt;
    return CElem{false, maskU(uval, bw)};
  }
  if (isa<FloatType>(ty)) {
    if (s.rfind("(_ +zero", 0) == 0)
      return CElem{false, fromAPF(llvm::APFloat::getZero(fpSem(ty), false))};
    if (s.rfind("(_ -zero", 0) == 0)
      return CElem{false, fromAPF(llvm::APFloat::getZero(fpSem(ty), true))};
    if (s.rfind("(_ +oo", 0) == 0) {
      if (isa<Float8E4M3FNType>(ty))
        return std::nullopt;
      return CElem{false, fromAPF(llvm::APFloat::getInf(fpSem(ty), false))};
    }
    if (s.rfind("(_ -oo", 0) == 0) {
      if (isa<Float8E4M3FNType>(ty))
        return std::nullopt;
      return CElem{false, fromAPF(llvm::APFloat::getInf(fpSem(ty), true))};
    }
    if (s.rfind("(_ NaN", 0) == 0)
      return CElem{false, fromAPF(llvm::APFloat::getNaN(fpSem(ty)))};
    if (s.rfind("(fp ", 0) == 0 && s.back() == ')') {
      std::istringstream iss(s.substr(4, s.size() - 5));
      std::string sg, ex, si;
      if (!(iss >> sg >> ex >> si))
        return std::nullopt;
      auto parseBitTok = [](const std::string &t, unsigned &nbits, uint64_t &out) -> bool {
        if (t.rfind("#x", 0) == 0) {
          nbits = static_cast<unsigned>(t.size() - 2) * 4;
          return parseU64(llvm::StringRef(t).substr(2), out, 16);
        }
        if (t.rfind("#b", 0) == 0) {
          nbits = static_cast<unsigned>(t.size() - 2);
          return parseU64(llvm::StringRef(t).substr(2), out, 2);
        }
        return false;
      };
      unsigned sb = 0, eb = 0, mb = 0;
      uint64_t sv = 0, ev = 0, mv = 0;
      if (!parseBitTok(sg, sb, sv) || !parseBitTok(ex, eb, ev) || !parseBitTok(si, mb, mv))
        return std::nullopt;
      if (sb != 1 || eb == 0 || mb == 0 || sb + eb + mb != bw || bw > 64)
        return std::nullopt;
      return CElem{false, (sv << (eb + mb)) | (ev << mb) | mv};
    }
    if (isa<Float8E4M3FNType>(ty)) {
      std::string lo = s;
      std::transform(lo.begin(), lo.end(), lo.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      if (lo == "inf" || lo == "+inf" || lo == "-inf" || lo == "infinity" || lo == "+infinity" ||
          lo == "-infinity")
        return std::nullopt;
    }
    llvm::APFloat f(fpSem(ty));
    auto res = f.convertFromString(s, llvm::APFloat::rmNearestTiesToEven);
    if (res)
      return CElem{false, fromAPF(f)};
    llvm::consumeError(res.takeError());
    return std::nullopt;
  }
  if (s.rfind("-0x", 0) == 0 || s.rfind("-0X", 0) == 0) {
    if (!parseU64(llvm::StringRef(s).substr(3), uval, 16))
      return std::nullopt;
    return CElem{false, maskU(0ULL - uval, bw)};
  }
  if (s.rfind("-0b", 0) == 0 || s.rfind("-0B", 0) == 0) {
    if (!parseU64(llvm::StringRef(s).substr(3), uval, 2))
      return std::nullopt;
    return CElem{false, maskU(0ULL - uval, bw)};
  }
  int64_t sval = 0;
  if (parseI64(s, sval, 10))
    return CElem{false, maskU(static_cast<uint64_t>(sval), bw)};
  if (parseU64(s, uval, 10))
    return CElem{false, maskU(uval, bw)};
  return std::nullopt;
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
  CTensor out{sh, ety, {}};
  size_t ta = raw.find_first_not_of(" \t\r\n");
  if (ta == std::string::npos) {
    if (errOut)
      *errOut = "Empty tensor argument value";
    return std::nullopt;
  }
  size_t tb = raw.find_last_not_of(" \t\r\n");
  std::string inner = raw.substr(ta, tb - ta + 1);
  if (inner.front() == '[') {
    if (inner.size() < 2 || inner.back() != ']') {
      if (errOut)
        *errOut = "Malformed tensor list (missing closing ']'): " + raw;
      return std::nullopt;
    }
    inner = inner.substr(1, inner.size() - 2);
  } else {
    auto e = parseAtom(inner, ety);
    if (!e) {
      if (errOut)
        *errOut = "Invalid tensor argument value: " + raw;
      return std::nullopt;
    }
    out.elems.assign(n, *e);
    return out;
  }
  int dep = 0;
  bool hasEllipsis = false;
  bool sawComma = false;
  std::string cur;
  auto pushTok = [&]() -> bool {
    size_t ca = cur.find_first_not_of(" \t\r\n");
    std::string trimmed =
        (ca == std::string::npos) ? "" : cur.substr(ca, cur.find_last_not_of(" \t\r\n") - ca + 1);
    if (trimmed == "...") {
      hasEllipsis = true;
      return true;
    }
    auto e = parseAtom(trimmed, ety);
    if (!e) {
      if (errOut)
        *errOut = "Invalid tensor element value: " + cur;
      return false;
    }
    out.elems.push_back(*e);
    return true;
  };
  for (char c : inner) {
    if (c == '(')
      ++dep;
    else if (c == ')')
      --dep;
    if (c == ',' && dep == 0) {
      sawComma = true;
      if (!pushTok())
        return std::nullopt;
      cur.clear();
    } else {
      cur.push_back(c);
    }
  }
  if (sawComma || cur.find_first_not_of(" \t\r\n") != std::string::npos) {
    if (!pushTok())
      return std::nullopt;
  }
  if (out.elems.empty()) {
    if (errOut)
      *errOut = "Empty tensor list argument: " + raw;
    return std::nullopt;
  }
  if (out.elems.size() > n || (!hasEllipsis && out.elems.size() != n)) {
    if (errOut)
      *errOut = "Tensor argument length " + std::to_string(out.elems.size()) +
                " does not match expected " + std::to_string(n);
    return std::nullopt;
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
  for (unsigned k = 0; k < nb; ++k)
    readAddrs.insert(addr + k);
  size_t seqIdx = volEvents.size();
  volEvents.push_back(CVolEvent{addr, nb});
  uint64_t h = (seqIdx + 1) * 0x9e3779b97f4a7c15ULL ^ (addr * 0xbf58476d1ce4e5b9ULL);
  return CElem{false, maskU(h, mlirScalarBitWidth(ety))};
}

void EvalState::storeBytes(uint64_t addr, const CElem &e, Type ety) {
  if (e.anyZero)
    approxHit = true;
  unsigned nb = mlirScalarByteWidth(ety);
  uint64_t raw = maskU(e.bits, mlirScalarBitWidth(ety));
  for (unsigned k = 0; k < nb; ++k) {
    uint64_t a = addr + k;
    writeAddrs.insert(a);
    mem[a] = {e.poison, static_cast<uint8_t>((raw >> (8 * k)) & 0xFF)};
  }
}

bool EvalState::hasPendingWrite(int bid) const {
  for (const auto &c : curAsync)
    if (c.bufId == bid)
      return true;
  for (const auto &g : pendingAsync)
    for (const auto &c : g)
      if (c.bufId == bid)
        return true;
  return false;
}

static bool flatIndicesOverlap(llvm::ArrayRef<int64_t> a, llvm::ArrayRef<int64_t> b) {
  if (a.empty() || b.empty())
    return false;
  std::vector<int64_t> sorted;
  sorted.reserve(a.size());
  for (int64_t v : a)
    if (v >= 0)
      sorted.push_back(v);
  if (sorted.empty())
    return false;
  std::sort(sorted.begin(), sorted.end());
  int64_t aMin = sorted.front();
  int64_t aMax = sorted.back();
  for (int64_t v : b) {
    if (v < aMin || v > aMax)
      continue;
    if (std::binary_search(sorted.begin(), sorted.end(), v))
      return true;
  }
  return false;
}

bool EvalState::hasPendingWrite(int bid, llvm::ArrayRef<int64_t> idxs) const {
  for (const auto &c : curAsync)
    if (c.bufId == bid && flatIndicesOverlap(c.idxs, idxs))
      return true;
  for (const auto &g : pendingAsync)
    for (const auto &c : g)
      if (c.bufId == bid && flatIndicesOverlap(c.idxs, idxs))
        return true;
  return false;
}

std::optional<std::vector<int64_t>> resolveMD(const CMemDesc &md) {
  size_t n = numelFromShape(md.shape);
  size_t br = md.baseShape.size();
  if (md.prefix.size() + md.shape.size() != br)
    return std::nullopt;
  if (!md.perm.empty() && md.perm.size() != md.shape.size())
    return std::nullopt;
  llvm::SmallVector<int64_t, 4> strides(br, 1);
  for (int d = static_cast<int>(br) - 2; d >= 0; --d)
    strides[d] = strides[d + 1] * md.baseShape[d + 1];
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
      if (full[d] < 0 || full[d] >= md.baseShape[d])
        oob = true;
      idx += full[d] * strides[d];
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
