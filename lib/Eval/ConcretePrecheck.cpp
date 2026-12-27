#include "EvalDetail.h"

#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include <iomanip>
#include <sstream>

using namespace mlir;

namespace veriton {

namespace {

static std::string fmtHexAtom(const CElem &e, Type ty) {
  if (e.poison)
    return "poison";
  unsigned bw = mlirScalarBitWidth(ty);
  uint64_t v = maskU(e.bits, bw);
  std::ostringstream oss;
  if (bw % 4 == 0) {
    oss << "#x" << std::hex << std::setw(static_cast<int>(bw / 4)) << std::setfill('0') << v;
  } else {
    oss << "#b";
    for (int b = static_cast<int>(bw) - 1; b >= 0; --b)
      oss << (((v >> b) & 1ULL) ? '1' : '0');
  }
  return oss.str();
}

static std::string fmtTensorHex(const CTensor &tv) {
  if (tv.elems.size() == 1)
    return fmtHexAtom(tv.elems[0], tv.elemTy);
  std::string s = "[";
  size_t lim = std::min<size_t>(tv.elems.size(), 8);
  for (size_t k = 0; k < lim; ++k) {
    if (k) s += ", ";
    s += fmtHexAtom(tv.elems[k], tv.elemTy);
  }
  if (tv.elems.size() > lim)
    s += ", ...";
  return s + "]";
}

static uint64_t seedBitsForType(Type ety, unsigned probeIdx, unsigned argIdx, size_t lane) {
  if (isa<triton::PointerType>(ety))
    return 0x10000ULL + (static_cast<uint64_t>(argIdx) * 0x10000ULL) +
           static_cast<uint64_t>(probeIdx * 0x1000ULL) + static_cast<uint64_t>(lane * 64);
  if (isa<FloatType>(ety)) {
    static const double kFloats[3] = {0.0, 1.0, -2.5};
    double d = kFloats[probeIdx % 3] + static_cast<double>((argIdx + lane) % 5) * 0.25;
    if (probeIdx == 0)
      d = 0.0;
    llvm::APFloat f(d);
    bool loses = false;
    f.convert(fpSem(ety), llvm::APFloat::rmNearestTiesToEven, &loses);
    return fromAPF(f);
  }
  unsigned bw = mlirScalarBitWidth(ety);
  if (probeIdx == 0)
    return 0;
  if (probeIdx == 1)
    return maskU(1ULL + lane, bw);
  uint64_t mix = (0x5A3C19ULL * (argIdx + 1) + 17ULL * lane + 3ULL);
  return maskU(mix, bw);
}

static std::map<std::string, std::string> buildCexMap(
    const std::vector<CVal> &args,
    const std::vector<CVal> &sRets,
    const std::vector<CVal> &tRets) {
  std::map<std::string, std::string> cex;
  for (size_t i = 0; i < args.size(); ++i)
    if (std::holds_alternative<CTensor>(args[i]))
      cex["%arg" + std::to_string(i)] = fmtTensorHex(std::get<CTensor>(args[i]));
  for (size_t i = 0; i < sRets.size() && i < tRets.size(); ++i) {
    if (std::holds_alternative<CTensor>(sRets[i]) &&
        std::holds_alternative<CTensor>(tRets[i])) {
      cex["src_ret_" + std::to_string(i)] = fmtTensorHex(std::get<CTensor>(sRets[i]));
      cex["tgt_ret_" + std::to_string(i)] = fmtTensorHex(std::get<CTensor>(tRets[i]));
    }
  }
  return cex;
}

} // namespace

ConcreteRefutation tryConcretePrecheck(Operation *srcFunc, Operation *tgtFunc,
                                       unsigned srcUnroll, unsigned tgtUnroll,
                                       bool checkMemory) {
  auto srcFI = dyn_cast<FunctionOpInterface>(srcFunc);
  auto tgtFI = dyn_cast<FunctionOpInterface>(tgtFunc);
  if (!srcFI || !tgtFI)
    return {};
  auto argTys = srcFI.getArgumentTypes();
  if (argTys.size() != tgtFI.getArgumentTypes().size() ||
      srcFI.getResultTypes().size() != tgtFI.getResultTypes().size())
    return {};

  // Conservatively bail out if arg hint attributes constrain valid inputs.
  for (unsigned i = 0; i < argTys.size(); ++i) {
    if (!isSupportedEvalType(argTys[i]))
      return {};
    for (DictionaryAttr d : {srcFI.getArgAttrDict(i), tgtFI.getArgAttrDict(i)}) {
      if (d && (d.contains("tt.divisibility") || d.contains("tt.contiguity") ||
                d.contains("tt.constancy")))
        return {};
    }
  }

  for (unsigned probe = 0; probe < 3; ++probe) {
    std::vector<CVal> args;
    args.reserve(argTys.size());
    for (unsigned i = 0; i < argTys.size(); ++i) {
      if (auto tdTy = dyn_cast<triton::TensorDescType>(argTys[i])) {
        CTensorDesc td;
        auto bsh = tdTy.getShape();
        td.blockShape.assign(bsh.begin(), bsh.end());
        td.elemTy = tdTy.getSignlessBlockType().getElementType();
        td.base = CElem{false, 0x10000ULL + static_cast<uint64_t>(i) * 0x10000ULL +
                                   static_cast<uint64_t>(probe) * 0x1000ULL};
        uint64_t stride = 1;
        td.shape.resize(bsh.size());
        td.strides.resize(bsh.size());
        for (int d = static_cast<int>(bsh.size()) - 1; d >= 0; --d) {
          uint64_t dimSz = static_cast<uint64_t>(bsh[d]) + probe;
          td.shape[d] = CElem{false, dimSz};
          td.strides[d] = CElem{false, stride};
          stride *= std::max<uint64_t>(dimSz, 1);
        }
        td.padNaN = (probe == 2);
        args.push_back(std::move(td));
        continue;
      }
      auto sh = getShapeVec(argTys[i]);
      Type ety = getElemType(argTys[i]);
      size_t n = numelFromShape(sh);
      CTensor tv{sh, ety, {}};
      tv.elems.reserve(n);
      for (size_t k = 0; k < n; ++k)
        tv.elems.push_back(CElem{false, seedBitsForType(ety, probe, i, k)});
      args.push_back(std::move(tv));
    }

    EvalState sSt, tSt;
    sSt.maxUnroll = srcUnroll;
    tSt.maxUnroll = tgtUnroll;
    std::vector<CVal> sRets, tRets;
    if (!ConcreteExec(sSt).execFunc(srcFunc, args, sRets) ||
        !ConcreteExec(tSt).execFunc(tgtFunc, args, tRets))
      return {};
    if (sSt.approxHit || tSt.approxHit)
      return {};
    if (sSt.boundHit || tSt.boundHit || sSt.ub)
      continue;

    if (tSt.ub)
      return {true, "Source is more defined than target (target triggered UB)",
              buildCexMap(args, sRets, tRets)};
    for (uint64_t a : tSt.readAddrs)
      if (!sSt.readAddrs.count(a))
        return {true, "Source is more defined than target (target triggered UB)",
                buildCexMap(args, sRets, tRets)};
    for (uint64_t a : tSt.writeAddrs)
      if (!sSt.writeAddrs.count(a))
        return {true, "Source is more defined than target (target triggered UB)",
                buildCexMap(args, sRets, tRets)};

    bool anyPoisonViol = false;
    bool anyValViol = false;
    for (size_t i = 0; i < sRets.size() && i < tRets.size(); ++i) {
      if (std::holds_alternative<CTensor>(sRets[i]) &&
          std::holds_alternative<CTensor>(tRets[i])) {
        const auto &sr = std::get<CTensor>(sRets[i]);
        const auto &tr = std::get<CTensor>(tRets[i]);
        if (sr.elems.size() != tr.elems.size())
          return {true, "Return element count mismatch", buildCexMap(args, sRets, tRets)};
        for (size_t k = 0; k < sr.elems.size(); ++k) {
          if (!sr.elems[k].poison && tr.elems[k].poison)
            anyPoisonViol = true;
          else if (!elemRefines(sr.elems[k], tr.elems[k], sr.elemTy))
            anyValViol = true;
        }
      }
    }
    if (anyPoisonViol)
      return {true, "Target is more poisonous than source", buildCexMap(args, sRets, tRets)};
    if (anyValViol)
      return {true, "Value mismatch", buildCexMap(args, sRets, tRets)};

    if (checkMemory) {
      std::set<uint64_t> allW = sSt.writeAddrs;
      allW.insert(tSt.writeAddrs.begin(), tSt.writeAddrs.end());
      for (uint64_t a : allW) {
        auto si = sSt.mem.find(a);
        auto ti = tSt.mem.find(a);
        bool sp = (si != sSt.mem.end()) ? si->second.first : false;
        uint8_t sb = (si != sSt.mem.end()) ? si->second.second : EvalState::initByte(a);
        bool tp = (ti != tSt.mem.end()) ? ti->second.first : false;
        uint8_t tb = (ti != tSt.mem.end()) ? ti->second.second : EvalState::initByte(a);
        if (!sp && (tp || sb != tb)) {
          auto cex = buildCexMap(args, sRets, tRets);
          std::ostringstream oss;
          oss << "#x" << std::hex << a;
          cex["mem_probe_addr"] = oss.str();
          return {true, "Mismatch in global memory", std::move(cex)};
        }
      }
    }
    if (sSt.volEvents != tSt.volEvents)
      return {true, "Volatile memory access mismatch", buildCexMap(args, sRets, tRets)};
  }
  return {};
}

} // namespace veriton
