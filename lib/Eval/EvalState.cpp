#include "EvalDetail.h"

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/Support/Error.h"

#include <sstream>

using namespace mlir;

namespace veriton {

bool isSupportedEvalType(Type ty) {
  if (auto tdTy = dyn_cast<triton::TensorDescType>(ty))
    return isSupportedEvalType(tdTy.getSignlessBlockType().getElementType());
  if (!isa<IntegerType, IndexType, FloatType, triton::PointerType, RankedTensorType>(ty))
    return false;
  Type ety = getElemType(ty);
  if (auto it = dyn_cast<IntegerType>(ety))
    return it.getWidth() <= 64;
  if (isa<FloatType>(ety))
    return isa<Float16Type, BFloat16Type, Float32Type, Float64Type, Float8E5M2Type>(ety);
  return isa<IndexType, triton::PointerType>(ety);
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

static CElem parseAtom(std::string s, Type ty) {
  auto trim = [](std::string x) {
    size_t a = x.find_first_not_of(" \t\r\n");
    size_t b = x.find_last_not_of(" \t\r\n");
    return (a == std::string::npos) ? "" : x.substr(a, b - a + 1);
  };
  s = trim(s);
  if (s == "poison")
    return CElem{true, 0};
  unsigned bw = mlirScalarBitWidth(ty);
  if (s.rfind("#x", 0) == 0)
    return CElem{false, maskU(std::stoull(s.substr(2), nullptr, 16), bw)};
  if (s.rfind("#b", 0) == 0)
    return CElem{false, maskU(std::stoull(s.substr(2), nullptr, 2), bw)};
  if (s.rfind("0x", 0) == 0)
    return CElem{false, maskU(std::stoull(s.substr(2), nullptr, 16), bw)};
  if (s.rfind("(_ +zero", 0) == 0)
    return CElem{false, fromAPF(llvm::APFloat::getZero(fpSem(ty), false))};
  if (s.rfind("(_ -zero", 0) == 0)
    return CElem{false, fromAPF(llvm::APFloat::getZero(fpSem(ty), true))};
  if (s.rfind("(_ +oo", 0) == 0)
    return CElem{false, fromAPF(llvm::APFloat::getInf(fpSem(ty), false))};
  if (s.rfind("(_ -oo", 0) == 0)
    return CElem{false, fromAPF(llvm::APFloat::getInf(fpSem(ty), true))};
  if (s.rfind("(_ NaN", 0) == 0)
    return CElem{false, fromAPF(llvm::APFloat::getNaN(fpSem(ty)))};
  if (s.rfind("(fp ", 0) == 0 && s.back() == ')') {
    std::istringstream iss(s.substr(4, s.size() - 5));
    std::string sg, ex, si;
    iss >> sg >> ex >> si;
    auto parseBitTok = [](const std::string &t, unsigned &nbits) -> uint64_t {
      if (t.rfind("#x", 0) == 0) {
        nbits = static_cast<unsigned>(t.size() - 2) * 4;
        return std::stoull(t.substr(2), nullptr, 16);
      }
      nbits = static_cast<unsigned>(t.size() - 2);
      return std::stoull(t.substr(2), nullptr, 2);
    };
    unsigned sb = 0, eb = 0, mb = 0;
    uint64_t sv = parseBitTok(sg, sb);
    uint64_t ev = parseBitTok(ex, eb);
    uint64_t mv = parseBitTok(si, mb);
    return CElem{false, (sv << (eb + mb)) | (ev << mb) | mv};
  }
  if (isa<FloatType>(ty)) {
    llvm::APFloat f(fpSem(ty));
    auto res = f.convertFromString(s, llvm::APFloat::rmNearestTiesToEven);
    if (res)
      return CElem{false, fromAPF(f)};
    llvm::consumeError(res.takeError());
  }
  return CElem{false, maskU(static_cast<uint64_t>(std::stoll(s, nullptr, 0)), bw)};
}

CTensor parseArgTensor(const std::string &raw, Type ty) {
  auto sh = getShapeVec(ty);
  Type ety = getElemType(ty);
  size_t n = numelFromShape(sh);
  if (sh.empty())
    return CTensor{sh, ety, {parseAtom(raw, ety)}};
  CTensor out{sh, ety, {}};
  std::string inner = raw;
  bool isList = (!inner.empty() && inner.front() == '[');
  if (isList) {
    inner.erase(inner.begin());
    if (!inner.empty() && inner.back() == ']')
      inner.pop_back();
  } else {
    out.elems.assign(n, parseAtom(raw, ety));
    return out;
  }
  int dep = 0;
  std::string cur;
  for (char c : inner) {
    if (c == '(') ++dep;
    else if (c == ')') --dep;
    if (c == ',' && dep == 0) {
      if (cur.find("...") == std::string::npos)
        out.elems.push_back(parseAtom(cur, ety));
      cur.clear();
    } else {
      cur.push_back(c);
    }
  }
  if (!cur.empty() && cur.find("...") == std::string::npos)
    out.elems.push_back(parseAtom(cur, ety));
  while (out.elems.size() < n)
    out.elems.push_back(CElem{false, 0});
  out.elems.resize(n);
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

std::vector<int64_t> resolveMD(const CMemDesc &md) {
  size_t n = numelFromShape(md.shape);
  size_t br = md.baseShape.size();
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
    int64_t idx = 0;
    for (size_t d = 0; d < br; ++d)
      idx += full[d] * strides[d];
    out.push_back(idx);
  }
  return out;
}

std::vector<std::string> getSupportedEvalOps() {
  return {
      "amdg.buffer_load", "amdg.buffer_store", "amdg.make_buffer_desc",
      "arith.addf", "arith.addi", "arith.andi", "arith.bitcast",
      "arith.ceildivsi", "arith.ceildivui", "arith.cmpf", "arith.cmpi",
      "arith.constant", "arith.divf", "arith.divsi", "arith.divui",
      "arith.extf", "arith.extsi", "arith.extui", "arith.floordivsi",
      "arith.fptosi", "arith.fptoui", "arith.index_cast", "arith.index_castui",
      "arith.maximumf", "arith.maxnumf", "arith.maxsi", "arith.maxui",
      "arith.minimumf", "arith.minnumf", "arith.minsi", "arith.minui",
      "arith.mulf", "arith.muli", "arith.negf", "arith.ori", "arith.remf",
      "arith.remsi", "arith.remui", "arith.select", "arith.shli", "arith.shrsi",
      "arith.shrui", "arith.sitofp", "arith.subf", "arith.subi", "arith.truncf",
      "arith.trunci", "arith.uitofp", "arith.xori",
      "builtin.unrealized_conversion_cast",
      "cf.br", "cf.cond_br",
      "func.return",
      "gluon.convert_layout",
      "llvm.intr.assume",
      "math.absf", "math.absi", "math.ceil", "math.copysign", "math.cos",
      "math.ctlz", "math.ctpop", "math.cttz", "math.erf", "math.exp",
      "math.exp2", "math.floor", "math.fma", "math.log", "math.log2",
      "math.round", "math.roundeven", "math.rsqrt", "math.sin", "math.sqrt",
      "math.tanh", "math.trunc",
      "scf.condition", "scf.for", "scf.if", "scf.while", "scf.yield",
      "tt.addptr", "tt.assert", "tt.atomic_cas", "tt.atomic_load",
      "tt.atomic_rmw", "tt.atomic_store", "tt.bitcast", "tt.broadcast",
      "tt.cat", "tt.clampf", "tt.descriptor_gather", "tt.descriptor_load",
      "tt.descriptor_scatter", "tt.descriptor_store", "tt.dot", "tt.expand_dims",
      "tt.extern_elementwise", "tt.fp_to_fp", "tt.gather", "tt.get_num_programs",
      "tt.get_program_id", "tt.histogram", "tt.int_to_ptr", "tt.join", "tt.load",
      "tt.make_range", "tt.make_tensor_descriptor", "tt.mulhiui", "tt.precise_divf", "tt.precise_sqrt", "tt.ptr_to_int",
      "tt.reduce", "tt.reduce.return", "tt.reshape", "tt.return", "tt.scan",
      "tt.scan.return", "tt.splat", "tt.split", "tt.store", "tt.trans",
      "tt.unsplat",
      "ttg.async_commit_group", "ttg.async_copy_global_to_local",
      "ttg.async_wait", "ttg.barrier", "ttg.convert_layout", "ttg.local_alloc",
      "ttg.local_dealloc", "ttg.local_load", "ttg.local_store",
      "ttg.memdesc_index", "ttg.memdesc_subslice", "ttg.memdesc_trans",
      "ttng.tc_gen5_mma", "ttng.tmem_alloc", "ttng.tmem_load",
      "ttng.tmem_store", "ttng.tmem_subslice", "ttng.tmem_wait",
      "ub.poison",
  };
}

} // namespace veriton
