// Independent Zero-Z3 Concrete MLIR Evaluator CLI for Triton.

#include "RegisterTritonDialects.h"
#include "veriton/Common.h"
#include "veriton/Eval.h"

#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace mlir;

namespace {

static llvm::cl::OptionCategory VeritonEvalCategory("Veriton-Eval Options");

static llvm::cl::list<std::string> InputFiles(llvm::cl::Positional,
                                              llvm::cl::desc("<input .mlir file(s)>"),
                                              llvm::cl::ZeroOrMore,
                                              llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<std::string> PassesArg(
    "passes",
    llvm::cl::desc("MLIR pass pipeline to run on input (default: Triton TTIR pipeline when a "
                   "single file lacks @src/@tgt)"),
    llvm::cl::init(""), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<std::string> FuncArg("func",
                                          llvm::cl::desc("Evaluate only the named function"),
                                          llvm::cl::init(""), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::list<std::string> ArgVals("arg",
                                           llvm::cl::desc("Concrete arg assignment: <idx>=<val>"),
                                           llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::list<std::string>
    MemInitVals("mem", llvm::cl::desc("Initial global memory bytes: <addr>=<hexbytes>"),
                llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<std::string>
    ProgramIdArg("program-id", llvm::cl::desc("Concrete program_id triple: x[,y[,z]]"),
                 llvm::cl::init(""), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<std::string>
    NumProgramsArg("num-programs", llvm::cl::desc("Concrete num_programs triple: x[,y[,z]]"),
                   llvm::cl::init(""), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<unsigned> UnrollArg("unroll", llvm::cl::desc("Max loop unroll bound"),
                                         llvm::cl::init(8), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<unsigned>
    SrcUnrollArg("src-unroll",
                 llvm::cl::desc("Override loop unroll bound for source (0 = use --unroll)"),
                 llvm::cl::init(0), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<unsigned>
    TgtUnrollArg("tgt-unroll",
                 llvm::cl::desc("Override loop unroll bound for target (0 = use --unroll)"),
                 llvm::cl::init(0), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<bool> CheckAxisInfo("check-axis-info",
                                         llvm::cl::desc("Verify concrete AxisInfo violation"),
                                         llvm::cl::init(false), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<bool>
    EvalSingle("eval",
               llvm::cl::desc("Evaluate single function(s) concretely and print outcome/returns"),
               llvm::cl::init(false), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<bool> ListOps("list-ops",
                                   llvm::cl::desc("List all supported MLIR operations and exit"),
                                   llvm::cl::init(false), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<bool>
    CexFull("cex-full",
            llvm::cl::desc("Print full tensor returns without truncating at 8 elements"),
            llvm::cl::init(false), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<bool>
    DumpMem("dump-mem", llvm::cl::desc("Print written global memory bytes in --eval mode"),
            llvm::cl::init(false), llvm::cl::cat(VeritonEvalCategory));

using MemInitList = std::vector<std::pair<uint64_t, std::vector<uint8_t>>>;

static bool parseMemInits(const llvm::cl::list<std::string> &rawList, MemInitList &out,
                          std::string &err) {
  out.clear();
  for (const std::string &raw : rawList) {
    size_t eq = raw.find('=');
    if (eq == std::string::npos || eq == 0) {
      err = "malformed --mem (expected <addr>=<hexbytes>): " + raw;
      return false;
    }
    llvm::StringRef addrStr = llvm::StringRef(raw).substr(0, eq).trim();
    llvm::StringRef hexStr = llvm::StringRef(raw).substr(eq + 1).trim();
    uint64_t addr = 0;
    if (addrStr.empty() || addrStr.starts_with("-") || addrStr.getAsInteger(0, addr)) {
      err = "invalid --mem address: " + addrStr.str();
      return false;
    }
    if (hexStr.starts_with("0x") || hexStr.starts_with("0X"))
      hexStr = hexStr.drop_front(2);
    if (hexStr.empty()) {
      err = "empty hex byte string in --mem: " + raw;
      return false;
    }
    if ((hexStr.size() & 1U) != 0) {
      err = "odd-length hex byte string in --mem: " + raw;
      return false;
    }
    std::vector<uint8_t> bytes;
    bytes.reserve(hexStr.size() / 2);
    for (size_t i = 0; i < hexStr.size(); i += 2) {
      unsigned hi = llvm::hexDigitValue(hexStr[i]);
      unsigned lo = llvm::hexDigitValue(hexStr[i + 1]);
      if (hi == ~0U || lo == ~0U) {
        err = "non-hex character in --mem: " + raw;
        return false;
      }
      bytes.push_back(static_cast<uint8_t>((hi << 4) | lo));
    }
    if (!bytes.empty() && addr > UINT64_MAX - (bytes.size() - 1)) {
      err = "address overflow in --mem: " + raw;
      return false;
    }
    out.emplace_back(addr, std::move(bytes));
  }
  return true;
}

struct GridConfig {
  uint32_t progId[3] = {0, 0, 0};
  uint32_t numProgs[3] = {1, 1, 1};
};

static bool parseGridTriple(llvm::StringRef raw, uint32_t out[3], llvm::StringRef flagName,
                            std::string &err) {
  if (raw.empty())
    return true;
  llvm::SmallVector<llvm::StringRef, 4> parts;
  raw.split(parts, ',');
  if (parts.empty() || parts.size() > 3) {
    err = "invalid " + flagName.str() + " (expected x[,y[,z]]): " + raw.str();
    return false;
  }
  for (size_t i = 0; i < parts.size(); ++i) {
    llvm::StringRef p = parts[i].trim();
    uint64_t v = 0;
    if (p.empty() || p.starts_with("-") || p.getAsInteger(0, v) || v > 0x7fffffffULL) {
      err = "invalid " + flagName.str() + " component: " + p.str();
      return false;
    }
    out[i] = static_cast<uint32_t>(v);
  }
  return true;
}

static void applyGridAndMem(veriton::EvalState &st, const MemInitList &inits,
                            const GridConfig &grid) {
  for (int d = 0; d < 3; ++d) {
    st.progId[d] = grid.progId[d];
    st.numProgs[d] = grid.numProgs[d];
  }
  for (const auto &[base, bytes] : inits)
    for (size_t k = 0; k < bytes.size(); ++k)
      st.mem[base + k] = {false, bytes[k]};
}

static uint64_t maskU(uint64_t v, unsigned bw) {
  return (bw >= 64) ? v : (v & ((1ULL << bw) - 1ULL));
}

static bool buildArgs(FunctionOpInterface fi, const std::map<unsigned, std::string> &argMap,
                      std::vector<veriton::CVal> &args) {
  args.clear();
  for (unsigned i = 0; i < fi.getNumArguments(); ++i) {
    Type ty = fi.getArgumentTypes()[i];
    if (!veriton::isSupportedEvalType(ty)) {
      llvm::outs() << "EVAL_UNSUPPORTED: unsupported arg type\n";
      return false;
    }
    if (auto tdTy = dyn_cast<triton::TensorDescType>(ty)) {
      if (argMap.count(i)) {
        llvm::errs() << "EVAL_ERROR: cannot pin non-tensor argument --arg=" << i << "\n";
        return false;
      }
      veriton::CTensorDesc td;
      auto bsh = tdTy.getShape();
      td.blockShape.assign(bsh.begin(), bsh.end());
      td.elemTy = tdTy.getSignlessBlockType().getElementType();
      td.base = veriton::CElem{false, 0x10000ULL + static_cast<uint64_t>(i) * 0x10000ULL};
      uint64_t stride = 1;
      td.shape.resize(bsh.size());
      td.strides.resize(bsh.size());
      for (int d = static_cast<int>(bsh.size()) - 1; d >= 0; --d) {
        uint64_t dimSz = static_cast<uint64_t>(bsh[d]) * 2;
        td.shape[d] = veriton::CElem{false, dimSz};
        td.strides[d] = veriton::CElem{false, stride};
        stride *= dimSz;
      }
      td.padNaN = false;
      args.push_back(std::move(td));
      continue;
    }
    if (argMap.count(i)) {
      std::string parseErr;
      auto parsed = veriton::parseArgTensor(argMap.at(i), ty, &parseErr);
      if (!parsed) {
        llvm::errs() << "EVAL_ERROR: " << parseErr << "\n";
        return false;
      }
      args.push_back(std::move(*parsed));
    } else {
      auto sh = veriton::getShapeVec(ty);
      Type ety = veriton::getElemType(ty);
      size_t n = veriton::numelFromShape(sh);
      std::vector<veriton::CElem> elems(n, {false, 0});
      DictionaryAttr argAttrs = fi.getArgAttrDict(i);
      auto contVec = argAttrs ? veriton::parseHintIntVec(argAttrs.get("tt.contiguity"))
                              : llvm::SmallVector<int64_t, 4>{};
      bool hasCont = false;
      for (int64_t c : contVec)
        if (c > 1)
          hasCont = true;
      if (hasCont && !sh.empty() && isa<IntegerType, IndexType, triton::PointerType>(ety)) {
        unsigned bw = veriton::mlirScalarBitWidth(ety);
        unsigned ptrStride = 1;
        if (auto pt = dyn_cast<triton::PointerType>(ety))
          ptrStride = veriton::mlirScalarByteWidth(pt.getPointeeType());
        size_t rank = sh.size();
        llvm::SmallVector<size_t, 4> strides(rank, 1);
        for (int d = static_cast<int>(rank) - 2; d >= 0; --d)
          strides[d] = strides[d + 1] * static_cast<size_t>(sh[d + 1]);
        for (size_t f = 0; f < n; ++f) {
          uint64_t v = 0;
          for (size_t d = 0; d < rank; ++d) {
            int64_t cont = (d < contVec.size() && contVec[d] > 1) ? contVec[d] : 1;
            if (cont > 1) {
              int64_t cd = static_cast<int64_t>((f / strides[d]) % static_cast<size_t>(sh[d]));
              v += static_cast<uint64_t>(cd % cont) * ptrStride;
            }
          }
          elems[f] = {false, maskU(v, bw)};
        }
      }
      args.push_back(veriton::CTensor{sh, ety, std::move(elems)});
    }
  }
  return true;
}

static int comparePair(Operation *sf, Operation *tf, llvm::StringRef fnName,
                       const std::map<unsigned, std::string> &argMap, const MemInitList &memInits,
                       const GridConfig &grid) {
  auto sFI = cast<FunctionOpInterface>(sf);
  auto tFI = cast<FunctionOpInterface>(tf);
  if (sFI.getNumArguments() != tFI.getNumArguments()) {
    llvm::errs() << "EVAL_ERROR: argument count mismatch (in @" << fnName << ")\n";
    return 2;
  }
  for (unsigned i = 0; i < sFI.getNumArguments(); ++i) {
    if (!veriton::typesStructurallyCompatible(sFI.getArgumentTypes()[i],
                                              tFI.getArgumentTypes()[i])) {
      llvm::errs() << "EVAL_ERROR: argument " << i << " type mismatch (in @" << fnName << ")\n";
      return 2;
    }
  }
  if (sFI.getNumResults() != tFI.getNumResults()) {
    llvm::errs() << "EVAL_ERROR: return count mismatch (in @" << fnName << ")\n";
    return 2;
  }
  for (unsigned i = 0; i < sFI.getNumResults(); ++i) {
    if (!veriton::typesStructurallyCompatible(sFI.getResultTypes()[i], tFI.getResultTypes()[i])) {
      llvm::errs() << "EVAL_ERROR: return " << i << " type mismatch (in @" << fnName << ")\n";
      return 2;
    }
  }
  std::vector<veriton::CVal> args;
  if (!buildArgs(sFI, argMap, args))
    return 2;

  veriton::EvalState sSt, tSt;
  sSt.maxUnroll = SrcUnrollArg ? SrcUnrollArg : UnrollArg;
  tSt.maxUnroll = TgtUnrollArg ? TgtUnrollArg : UnrollArg;
  applyGridAndMem(sSt, memInits, grid);
  applyGridAndMem(tSt, memInits, grid);
  for (unsigned i = 0; i < args.size(); ++i) {
    if (!std::holds_alternative<veriton::CTensor>(args[i]))
      continue;
    const auto &tv = std::get<veriton::CTensor>(args[i]);
    veriton::checkConcreteArgHintsUB(tv, sFI.getArgAttrDict(i), sSt, "src");
    veriton::checkConcreteArgHintsUB(tv, tFI.getArgAttrDict(i), tSt, "tgt");
  }
  std::vector<veriton::CVal> sRets, tRets;
  if (!sSt.ub && !veriton::ConcreteExec(sSt).execFunc(sf, args, sRets)) {
    llvm::outs() << "EVAL_UNSUPPORTED: src (@" << fnName << "): " << sSt.err << "\n";
    return 2;
  }
  if (!tSt.ub && !veriton::ConcreteExec(tSt).execFunc(tf, args, tRets)) {
    llvm::outs() << "EVAL_UNSUPPORTED: tgt (@" << fnName << "): " << tSt.err << "\n";
    return 2;
  }
  if (sSt.boundHit || tSt.boundHit) {
    llvm::outs() << "EVAL_BOUND_HIT (in @" << fnName << ")\n";
    return 2;
  }
  if (sSt.approxHit || tSt.approxHit) {
    llvm::outs() << "EVAL_APPROX: unmodeled approximation encountered (in @" << fnName << ")\n";
    return 2;
  }
  if (sSt.ub) {
    llvm::outs() << "DISAGREE_SRC_UB: " << sSt.ubReason << " (in @" << fnName << ")\n";
    return 3;
  }
  if (tSt.ub) {
    llvm::outs() << "CONFIRMED_UB: " << tSt.ubReason << " (in @" << fnName << ")\n";
    return 1;
  }

  if (sRets.size() != tRets.size()) {
    llvm::errs() << "EVAL_ERROR: return count mismatch (in @" << fnName << ")\n";
    return 2;
  }
  Type i32Ty = IntegerType::get(sf->getContext(), 32);
  Type i64Ty = IntegerType::get(sf->getContext(), 64);
  for (size_t i = 0; i < sRets.size(); ++i) {
    if (sRets[i].index() != tRets[i].index()) {
      llvm::errs() << "EVAL_ERROR: ret[" << i << "] value kind mismatch (in @" << fnName << ")\n";
      return 2;
    }
    if (std::holds_alternative<veriton::CTensor>(sRets[i])) {
      const auto &sr = std::get<veriton::CTensor>(sRets[i]);
      const auto &tr = std::get<veriton::CTensor>(tRets[i]);
      if (sr.elems.size() != tr.elems.size()) {
        llvm::outs() << "CONFIRMED_VAL: ret[" << i << "] size mismatch: src=" << sr.elems.size()
                     << " != tgt=" << tr.elems.size() << "\n";
        return 1;
      }
      for (size_t k = 0; k < sr.elems.size(); ++k) {
        if (!veriton::elemRefines(sr.elems[k], tr.elems[k], sr.elemTy)) {
          llvm::outs() << "CONFIRMED_VAL: ret[" << i << "][" << k
                       << "]: src=" << veriton::fmtEvalElem(sr.elems[k], sr.elemTy)
                       << " != tgt=" << veriton::fmtEvalElem(tr.elems[k], tr.elemTy) << "\n";
          return 1;
        }
      }
    } else if (std::holds_alternative<veriton::CTensorDesc>(sRets[i])) {
      const auto &sd = std::get<veriton::CTensorDesc>(sRets[i]);
      const auto &td = std::get<veriton::CTensorDesc>(tRets[i]);
      if (sd.blockShape != td.blockShape || sd.shape.size() != td.shape.size() ||
          sd.strides.size() != td.strides.size() || sd.elemTy != td.elemTy) {
        llvm::outs() << "CONFIRMED_VAL: ret[" << i << "] descriptor metadata mismatch\n";
        return 1;
      }
      if (!veriton::elemRefines(sd.base, td.base, i64Ty)) {
        llvm::outs() << "CONFIRMED_VAL: ret[" << i << "].base mismatch\n";
        return 1;
      }
      for (size_t d = 0; d < sd.shape.size(); ++d) {
        if (!veriton::elemRefines(sd.shape[d], td.shape[d], i32Ty)) {
          llvm::outs() << "CONFIRMED_VAL: ret[" << i << "].shape[" << d << "] mismatch\n";
          return 1;
        }
      }
      for (size_t d = 0; d < sd.strides.size(); ++d) {
        if (!veriton::elemRefines(sd.strides[d], td.strides[d], i64Ty)) {
          llvm::outs() << "CONFIRMED_VAL: ret[" << i << "].strides[" << d << "] mismatch\n";
          return 1;
        }
      }
      if (!sd.padPoison && (td.padPoison || sd.padNaN != td.padNaN)) {
        llvm::outs() << "CONFIRMED_VAL: ret[" << i << "].pad mismatch\n";
        return 1;
      }
    } else if (std::holds_alternative<veriton::CBufferDesc>(sRets[i])) {
      const auto &sb = std::get<veriton::CBufferDesc>(sRets[i]);
      const auto &tb = std::get<veriton::CBufferDesc>(tRets[i]);
      if (!veriton::elemRefines(sb.base, tb.base, i64Ty) ||
          !veriton::elemRefines(sb.numRecords, tb.numRecords, i32Ty)) {
        llvm::outs() << "CONFIRMED_VAL: ret[" << i << "] buffer descriptor mismatch\n";
        return 1;
      }
    } else if (!std::holds_alternative<veriton::CToken>(sRets[i])) {
      llvm::outs() << "EVAL_UNSUPPORTED: unsupported non-tensor return kind\n";
      return 2;
    }
  }

  for (uint64_t a : tSt.readAddrs) {
    if (!sSt.readAddrs.count(a)) {
      llvm::outs() << "CONFIRMED_OOB_READ_UB: tgt read addr 0x" << llvm::format_hex_no_prefix(a, 1)
                   << " never read by src\n";
      return 1;
    }
  }
  for (uint64_t a : tSt.writeAddrs) {
    if (!sSt.writeAddrs.count(a)) {
      llvm::outs() << "CONFIRMED_OOB_WRITE_UB: tgt wrote addr 0x"
                   << llvm::format_hex_no_prefix(a, 1) << " never written by src\n";
      return 1;
    }
  }

  std::set<uint64_t> allW = sSt.writeAddrs;
  allW.insert(tSt.writeAddrs.begin(), tSt.writeAddrs.end());
  for (uint64_t a : allW) {
    auto si = sSt.mem.find(a);
    auto ti = tSt.mem.find(a);
    bool sp = (si != sSt.mem.end()) ? si->second.first : false;
    uint8_t sb = (si != sSt.mem.end()) ? si->second.second : veriton::EvalState::initByte(a);
    bool tp = (ti != tSt.mem.end()) ? ti->second.first : false;
    uint8_t tb = (ti != tSt.mem.end()) ? ti->second.second : veriton::EvalState::initByte(a);
    if (!sp && (tp || sb != tb)) {
      llvm::outs() << "CONFIRMED_MEM: addr=0x" << llvm::format_hex_no_prefix(a, 1) << " src=0x"
                   << llvm::format_hex_no_prefix(sb, 2)
                   << " != tgt=" << (tp ? std::string("poison") : ("0x" + llvm::utohexstr(tb)))
                   << "\n";
      return 1;
    }
  }
  if (sSt.volEvents != tSt.volEvents) {
    llvm::outs() << "CONFIRMED_VOLATILE: src events=" << sSt.volEvents.size()
                 << " != tgt events=" << tSt.volEvents.size() << "\n";
    return 1;
  }
  return 0;
}

static int evalSingleFunc(Operation *fn, const std::string &name,
                          const std::map<unsigned, std::string> &argMap,
                          const MemInitList &memInits, const GridConfig &grid) {
  auto fi = cast<FunctionOpInterface>(fn);
  std::vector<veriton::CVal> args;
  if (!buildArgs(fi, argMap, args))
    return 2;

  veriton::EvalState st;
  st.maxUnroll = UnrollArg;
  applyGridAndMem(st, memInits, grid);
  for (unsigned i = 0; i < args.size(); ++i) {
    if (!std::holds_alternative<veriton::CTensor>(args[i]))
      continue;
    veriton::checkConcreteArgHintsUB(std::get<veriton::CTensor>(args[i]), fi.getArgAttrDict(i), st,
                                     "entry");
  }
  std::vector<veriton::CVal> rets;
  if (!st.ub && !veriton::ConcreteExec(st).execFunc(fn, args, rets)) {
    llvm::outs() << "EVAL_UNSUPPORTED: " << st.err << "\n";
    return 2;
  }
  if (st.boundHit) {
    llvm::outs() << "EVAL_BOUND_HIT\n";
    return 2;
  }
  if (st.approxHit) {
    llvm::outs() << "EVAL_APPROX: unmodeled approximation encountered\n";
    return 2;
  }
  llvm::outs() << "----------------------------------------\n";
  llvm::outs() << "Function: @" << name << "\n";
  if (st.ub) {
    llvm::outs() << "Outcome: UB (" << st.ubReason << ")\n";
    return 1;
  }
  llvm::outs() << "Outcome: OK\n";
  bool anyPoison = false;
  for (size_t i = 0; i < rets.size(); ++i) {
    if (std::holds_alternative<veriton::CTensor>(rets[i])) {
      const auto &tv = std::get<veriton::CTensor>(rets[i]);
      for (const auto &e : tv.elems)
        if (e.poison)
          anyPoison = true;
      llvm::outs() << "  ret_" << i << " = ";
      if (tv.elems.size() == 1) {
        llvm::outs() << veriton::fmtEvalElem(tv.elems[0], tv.elemTy) << "\n";
      } else {
        llvm::outs() << "[";
        size_t lim = CexFull ? tv.elems.size() : std::min<size_t>(tv.elems.size(), 8);
        for (size_t k = 0; k < lim; ++k) {
          if (k)
            llvm::outs() << ", ";
          llvm::outs() << veriton::fmtEvalElem(tv.elems[k], tv.elemTy);
        }
        if (tv.elems.size() > lim)
          llvm::outs() << ", ...";
        llvm::outs() << "]\n";
      }
    } else if (std::holds_alternative<veriton::CTensorDesc>(rets[i])) {
      const auto &td = std::get<veriton::CTensorDesc>(rets[i]);
      Type i32Ty = IntegerType::get(fn->getContext(), 32);
      Type i64Ty = IntegerType::get(fn->getContext(), 64);
      if (td.base.poison)
        anyPoison = true;
      for (const auto &e : td.shape)
        if (e.poison)
          anyPoison = true;
      for (const auto &e : td.strides)
        if (e.poison)
          anyPoison = true;
      llvm::outs() << "  ret_" << i << " = {base=" << veriton::fmtEvalElem(td.base, i64Ty)
                   << ", shape=[";
      for (size_t d = 0; d < td.shape.size(); ++d) {
        if (d)
          llvm::outs() << ", ";
        llvm::outs() << veriton::fmtEvalElem(td.shape[d], i32Ty);
      }
      llvm::outs() << "], strides=[";
      for (size_t d = 0; d < td.strides.size(); ++d) {
        if (d)
          llvm::outs() << ", ";
        llvm::outs() << veriton::fmtEvalElem(td.strides[d], i64Ty);
      }
      if (td.padPoison)
        anyPoison = true;
      llvm::outs() << "], pad=" << (td.padPoison ? "poison" : (td.padNaN ? "nan" : "zero"))
                   << "}\n";
    } else if (std::holds_alternative<veriton::CBufferDesc>(rets[i])) {
      const auto &bd = std::get<veriton::CBufferDesc>(rets[i]);
      Type i32Ty = IntegerType::get(fn->getContext(), 32);
      Type i64Ty = IntegerType::get(fn->getContext(), 64);
      if (bd.base.poison || bd.numRecords.poison)
        anyPoison = true;
      llvm::outs() << "  ret_" << i << " = {base=" << veriton::fmtEvalElem(bd.base, i64Ty)
                   << ", num_records=" << veriton::fmtEvalElem(bd.numRecords, i32Ty) << "}\n";
    }
  }
  llvm::outs() << "Return poison: " << (anyPoison ? "yes" : "no") << "\n";
  if (DumpMem) {
    for (uint64_t a : st.writeAddrs) {
      auto it = st.mem.find(a);
      llvm::outs() << "  mem[0x" << llvm::format_hex_no_prefix(a, 1) << "] = ";
      if (it != st.mem.end() && it->second.first)
        llvm::outs() << "poison\n";
      else
        llvm::outs() << "0x"
                     << llvm::format_hex_no_prefix(it != st.mem.end()
                                                       ? it->second.second
                                                       : veriton::EvalState::initByte(a),
                                                   2)
                     << "\n";
    }
  }
  return 0;
}

static llvm::SmallPtrSet<Operation *, 16> collectCalledPrivate(ModuleOp mod) {
  llvm::SmallPtrSet<Operation *, 16> calledPrivate;
  mod.walk([&](Operation *op) {
    StringRef calleeName;
    if (auto tc = dyn_cast<triton::CallOp>(op))
      calleeName = tc.getCallee();
    else if (auto fc = dyn_cast<func::CallOp>(op))
      calleeName = fc.getCallee();
    if (!calleeName.empty()) {
      if (auto callee = mod.lookupSymbol<FunctionOpInterface>(calleeName))
        if (callee.isPrivate())
          calledPrivate.insert(callee.getOperation());
    }
  });
  return calledPrivate;
}

static int runAxisInfoCheck(ModuleOp mod, const std::map<unsigned, std::string> &argMap,
                            const MemInitList &memInits, const GridConfig &grid) {
  llvm::DenseMap<Operation *, std::vector<DictionaryAttr>> origArgAttrs;
  for (Operation &op : mod.getBody()->getOperations()) {
    auto fi = dyn_cast<FunctionOpInterface>(op);
    if (!fi || fi.isExternal())
      continue;
    std::vector<DictionaryAttr> attrs;
    attrs.reserve(fi.getNumArguments());
    for (unsigned i = 0; i < fi.getNumArguments(); ++i)
      attrs.push_back(fi.getArgAttrDict(i));
    origArgAttrs[&op] = std::move(attrs);
  }
  struct RestoreArgAttrs {
    llvm::DenseMap<Operation *, std::vector<DictionaryAttr>> &saved;
    ~RestoreArgAttrs() {
      for (auto &[op, attrs] : saved) {
        if (auto fi = dyn_cast<FunctionOpInterface>(op))
          for (unsigned i = 0; i < attrs.size() && i < fi.getNumArguments(); ++i)
            fi.setArgAttrs(i, attrs[i]);
      }
    }
  } restoreGuard{origArgAttrs};
  std::string hintErr;
  if (!veriton::validateModuleAxisHints(mod, hintErr)) {
    llvm::outs() << "EVAL_UNSUPPORTED: " << hintErr << "\n";
    return 2;
  }
  triton::ModuleAxisInfoAnalysis axisAnalysis(mod);
  for (auto &[op, attrs] : origArgAttrs) {
    if (auto fi = dyn_cast<FunctionOpInterface>(op))
      for (unsigned i = 0; i < attrs.size() && i < fi.getNumArguments(); ++i)
        fi.setArgAttrs(i, attrs[i]);
  }
  auto calledPrivate = collectCalledPrivate(mod);
  bool matchedAny = false;
  for (Operation &op : mod.getBody()->getOperations()) {
    auto fi = dyn_cast<FunctionOpInterface>(op);
    if (!fi || fi.isExternal())
      continue;
    if (!FuncArg.empty()) {
      if (fi.getName() != FuncArg)
        continue;
    } else if (fi.isPrivate() && calledPrivate.contains(&op)) {
      continue;
    }
    matchedAny = true;
    std::vector<veriton::CVal> args;
    if (!buildArgs(fi, argMap, args))
      return 2;
    veriton::EvalState st;
    st.maxUnroll = UnrollArg;
    applyGridAndMem(st, memInits, grid);
    const auto &savedAttrs = origArgAttrs[&op];
    for (unsigned i = 0; i < args.size() && i < savedAttrs.size(); ++i) {
      if (std::holds_alternative<veriton::CTensor>(args[i]))
        veriton::checkConcreteArgHintsUB(std::get<veriton::CTensor>(args[i]), savedAttrs[i], st,
                                         "entry");
    }
    std::vector<veriton::CVal> rets;
    std::vector<std::pair<Value, veriton::CVal>> rec;
    if (!st.ub && !veriton::ConcreteExec(st).execFunc(&op, args, rets, &rec)) {
      llvm::outs() << "EVAL_UNSUPPORTED: " << st.err << "\n";
      return 2;
    }
    if (st.boundHit) {
      llvm::outs() << "EVAL_BOUND_HIT: loop/recursion unroll bound reached\n";
      return 2;
    }
    if (st.approxHit) {
      llvm::outs() << "EVAL_APPROX: unmodeled approximation encountered\n";
      return 2;
    }
    if (st.ub) {
      llvm::outs() << "DISAGREE_SRC_UB: " << st.ubReason << "\n";
      return 3;
    }
    for (auto &[val, cv] : rec) {
      if (!std::holds_alternative<veriton::CTensor>(cv))
        continue;
      const auto &tv = std::get<veriton::CTensor>(cv);
      bool isIntOrPtr = isa<IntegerType, IndexType, triton::PointerType>(tv.elemTy);
      bool isFloat = isa<FloatType>(tv.elemTy);
      if ((!isIntOrPtr && !isFloat) || tv.elems.empty())
        continue;
      auto *ai = axisAnalysis.getAxisInfo(val);
      if (!ai || ai->getRank() == 0)
        continue;
      unsigned bw = veriton::mlirScalarBitWidth(tv.elemTy);
      unsigned ptrStride =
          isa<triton::PointerType>(tv.elemTy)
              ? veriton::mlirScalarByteWidth(cast<triton::PointerType>(tv.elemTy).getPointeeType())
              : 1;
      auto sh = tv.shape;
      if (sh.empty())
        sh.push_back(1);
      if (static_cast<int>(sh.size()) != ai->getRank())
        continue;
      llvm::SmallVector<size_t, 4> strides(sh.size(), 1);
      for (int d = static_cast<int>(sh.size()) - 2; d >= 0; --d)
        strides[d] = strides[d + 1] * static_cast<size_t>(sh[d + 1]);
      if (isIntOrPtr) {
        if (auto cval = ai->getConstantValue()) {
          uint64_t exp = maskU(cval->zextOrTrunc(bw).getZExtValue(), bw);
          for (size_t i = 0; i < tv.elems.size(); ++i)
            if (!tv.elems[i].poison && maskU(tv.elems[i].bits, bw) != exp) {
              llvm::outs() << "CONFIRMED_AXISINFO: constantValue mismatch at [" << i << "]\n";
              return 1;
            }
        }
      }
      for (size_t d = 0; d < sh.size(); ++d) {
        int64_t cont = std::max<int64_t>(1, ai->getContiguity(d));
        int64_t div = ai->getDivisibility(d);
        int64_t cons = std::max<int64_t>(1, ai->getConstancy(d));
        int64_t dimSz = sh[d];
        if (isIntOrPtr && (cont > 1 || div > 1)) {
          for (size_t baseF = 0; baseF < tv.elems.size(); ++baseF) {
            int64_t baseCd =
                static_cast<int64_t>((baseF / strides[d]) % static_cast<size_t>(dimSz));
            if ((baseCd % cont) != 0)
              continue;
            int64_t groupLen = std::min<int64_t>(cont, dimSz - baseCd);
            bool hasDef = false;
            uint64_t firstBase = 0;
            for (int64_t k = 0; k < groupLen; ++k) {
              size_t f = baseF + static_cast<size_t>(k) * strides[d];
              if (tv.elems[f].poison)
                continue;
              uint64_t impliedBase =
                  maskU(tv.elems[f].bits - static_cast<uint64_t>(k) * ptrStride, bw);
              if (cont > 1) {
                if (hasDef && impliedBase != firstBase) {
                  uint64_t exp = maskU(firstBase + static_cast<uint64_t>(k) * ptrStride, bw);
                  llvm::outs() << "CONFIRMED_AXISINFO: contiguity=" << cont << " violated at [" << f
                               << "]: got 0x"
                               << llvm::format_hex_no_prefix(maskU(tv.elems[f].bits, bw), 1)
                               << " != expected 0x" << llvm::format_hex_no_prefix(exp, 1) << "\n";
                  return 1;
                }
                if (!hasDef) {
                  firstBase = impliedBase;
                  hasDef = true;
                }
              }
              if (div > 1 && (impliedBase % static_cast<uint64_t>(div)) != 0) {
                llvm::outs() << "CONFIRMED_AXISINFO: divisibility=" << div << " violated at [" << f
                             << "]: base=0x" << llvm::format_hex_no_prefix(impliedBase, 1) << "\n";
                return 1;
              }
            }
          }
        }
        if (cons > 1) {
          for (size_t baseF = 0; baseF < tv.elems.size(); ++baseF) {
            int64_t baseCd =
                static_cast<int64_t>((baseF / strides[d]) % static_cast<size_t>(dimSz));
            if ((baseCd % cons) != 0)
              continue;
            int64_t groupLen = std::min<int64_t>(cons, dimSz - baseCd);
            if (groupLen <= 1)
              continue;
            if (isFloat) {
              for (int64_t k = 0; k < groupLen; ++k) {
                size_t f = baseF + static_cast<size_t>(k) * strides[d];
                if (!tv.elems[f].poison && tv.elems[f].anyZero) {
                  llvm::outs() << "EVAL_APPROX: unmodeled approximation encountered\n";
                  return 2;
                }
              }
            }
            bool hasDef = false;
            uint64_t firstBits = 0;
            for (int64_t k = 0; k < groupLen; ++k) {
              size_t f = baseF + static_cast<size_t>(k) * strides[d];
              if (tv.elems[f].poison)
                continue;
              uint64_t curBits = maskU(tv.elems[f].bits, bw);
              if (hasDef && curBits != firstBits) {
                llvm::outs() << "CONFIRMED_AXISINFO: constancy=" << cons << " violated at [" << f
                             << "]\n";
                return 1;
              }
              if (!hasDef) {
                firstBits = curBits;
                hasDef = true;
              }
            }
          }
        }
      }
    }
  }
  if (!matchedAny) {
    llvm::errs() << "EVAL_ERROR: No matching defined functions found\n";
    return 2;
  }
  llvm::outs() << "AXISINFO_CONCRETE_OK\n";
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM y(argc, argv);
  DialectRegistry reg;
  registerTritonDialects(reg);
  reg.insert<mlir::func::FuncDialect>();
  mlir::func::registerInlinerExtension(reg);
  llvm::cl::SetVersionPrinter([](llvm::raw_ostream &os) { os << "Veriton-Eval (zero-Z3)\n"; });
  llvm::cl::HideUnrelatedOptions(VeritonEvalCategory);
  llvm::cl::ParseCommandLineOptions(argc, argv,
                                    "Veriton-Eval: Zero-Z3 Concrete MLIR Evaluator for Triton\n");

  if (ListOps) {
    for (const auto &op : veriton::getSupportedEvalOps())
      llvm::outs() << op << "\n";
    return 0;
  }
  if (InputFiles.empty()) {
    llvm::errs() << "EVAL_ERROR: missing input .mlir file\n";
    return 2;
  }
  if (InputFiles.size() > 2) {
    llvm::errs() << "EVAL_ERROR: expected at most 2 input .mlir files\n";
    return 2;
  }
  if (InputFiles.size() == 2 && !PassesArg.empty()) {
    llvm::errs() << "EVAL_ERROR: cannot combine 2 input files with --passes\n";
    return 2;
  }
  if (EvalSingle && CheckAxisInfo) {
    llvm::errs() << "EVAL_ERROR: cannot combine --eval with --check-axis-info\n";
    return 2;
  }
  if ((EvalSingle || CheckAxisInfo) && InputFiles.size() > 1) {
    llvm::errs() << "EVAL_ERROR: cannot combine --eval/--check-axis-info with 2 input files\n";
    return 2;
  }
  if ((EvalSingle || CheckAxisInfo) && !PassesArg.empty()) {
    llvm::errs() << "EVAL_ERROR: cannot combine --eval/--check-axis-info with --passes\n";
    return 2;
  }
  if (UnrollArg == 0) {
    llvm::errs() << "EVAL_ERROR: --unroll must be >= 1\n";
    return 2;
  }

  MLIRContext ctx(reg);
  ctx.loadAllAvailableDialects();

  std::string err;
  std::map<unsigned, std::string> argMap;
  if (!veriton::parseArgAssignments(ArgVals, argMap, err)) {
    llvm::errs() << "EVAL_ERROR: " << err << "\n";
    return 2;
  }
  MemInitList memInits;
  if (!parseMemInits(MemInitVals, memInits, err)) {
    llvm::errs() << "EVAL_ERROR: " << err << "\n";
    return 2;
  }
  GridConfig grid;
  if (!parseGridTriple(ProgramIdArg, grid.progId, "--program-id", err) ||
      !parseGridTriple(NumProgramsArg, grid.numProgs, "--num-programs", err)) {
    llvm::errs() << "EVAL_ERROR: " << err << "\n";
    return 2;
  }
  for (int d = 0; d < 3; ++d) {
    if (grid.numProgs[d] == 0) {
      llvm::errs() << "EVAL_ERROR: --num-programs components must be >= 1\n";
      return 2;
    }
    if (grid.progId[d] >= grid.numProgs[d]) {
      if (NumProgramsArg.empty()) {
        if (grid.progId[d] >= 0x7fffffffU) {
          llvm::errs() << "EVAL_ERROR: --program-id=" << grid.progId[d]
                       << " exceeds maximum valid i32 grid size\n";
          return 2;
        }
        grid.numProgs[d] = grid.progId[d] + 1;
      } else {
        llvm::errs() << "EVAL_ERROR: --program-id must be < --num-programs\n";
        return 2;
      }
    }
  }

  auto validateArgIndices =
      [&](const std::vector<std::pair<std::string, Operation *>> &funcs) -> bool {
    unsigned maxArgs = 0;
    for (const auto &[nm, fn] : funcs)
      maxArgs = std::max(maxArgs, cast<FunctionOpInterface>(fn).getNumArguments());
    for (const auto &[idx, _] : argMap) {
      if (idx >= maxArgs) {
        llvm::errs() << "EVAL_ERROR: --arg index " << idx << " out of range (max function arity is "
                     << maxArgs << ")\n";
        return false;
      }
    }
    return true;
  };

  if (EvalSingle) {
    auto mod = veriton::parseMLIRFile(ctx, InputFiles[0], err);
    if (!mod) {
      llvm::errs() << "EVAL_ERROR: " << err << "\n";
      return 2;
    }
    auto funcs = veriton::listDefinedFuncs(*mod, FuncArg);
    if (funcs.empty()) {
      llvm::errs() << "EVAL_ERROR: No matching defined functions found\n";
      return 2;
    }
    if (!validateArgIndices(funcs))
      return 2;
    int worstRc = 0;
    for (const auto &[nm, fn] : funcs) {
      int rc = evalSingleFunc(fn, nm, argMap, memInits, grid);
      if (rc == 2)
        return 2;
      if (rc != 0)
        worstRc = rc;
    }
    return worstRc;
  }

  if (CheckAxisInfo) {
    auto mod = veriton::parseMLIRFile(ctx, InputFiles[0], err);
    if (!mod) {
      llvm::errs() << "EVAL_ERROR: " << err << "\n";
      return 2;
    }
    auto funcs = veriton::listDefinedFuncs(*mod, FuncArg);
    if (FuncArg.empty()) {
      auto calledPrivate = collectCalledPrivate(*mod);
      funcs.erase(std::remove_if(funcs.begin(), funcs.end(),
                                 [&](const auto &p) {
                                   auto fi = cast<FunctionOpInterface>(p.second);
                                   return fi.isPrivate() && calledPrivate.contains(p.second);
                                 }),
                  funcs.end());
    }
    if (funcs.empty()) {
      llvm::errs() << "EVAL_ERROR: No matching defined functions found\n";
      return 2;
    }
    if (!validateArgIndices(funcs))
      return 2;
    return runAxisInfoCheck(*mod, argMap, memInits, grid);
  }

  auto compareModules = [&](ModuleOp sMod, ModuleOp tMod, bool skipDeletedPrivate = false) -> int {
    auto funcs = veriton::listDefinedFuncs(sMod, FuncArg);
    if (funcs.empty()) {
      llvm::errs() << "EVAL_ERROR: No matching defined functions found\n";
      return 2;
    }
    std::vector<std::pair<std::string, Operation *>> activeFuncs;
    for (const auto &[nm, sf] : funcs) {
      Operation *tf = veriton::findFuncByName(tMod, nm);
      if (!tf && skipDeletedPrivate && FuncArg.empty()) {
        if (auto sym = dyn_cast<SymbolOpInterface>(sf); sym && sym.isPrivate())
          continue;
      }
      activeFuncs.emplace_back(nm, sf);
    }
    if (activeFuncs.empty()) {
      llvm::errs() << "EVAL_ERROR: No matching defined functions found\n";
      return 2;
    }
    if (!validateArgIndices(activeFuncs))
      return 2;
    bool sawSrcUB = false;
    for (const auto &[nm, sf] : activeFuncs) {
      Operation *tf = veriton::findFuncByName(tMod, nm);
      if (!tf) {
        llvm::errs() << "EVAL_ERROR: missing @" << nm << "\n";
        return 2;
      }
      int rc = comparePair(sf, tf, nm, argMap, memInits, grid);
      if (rc == 1 || rc == 2)
        return rc;
      if (rc == 3)
        sawSrcUB = true;
    }
    if (sawSrcUB)
      return 3;
    llvm::outs() << "DISAGREE_EQUAL\n";
    return 0;
  };

  auto compareWithPipeline = [&](ModuleOp sMod, llvm::StringRef pipeline) -> int {
    OwningOpRef<ModuleOp> tMod = cast<ModuleOp>(sMod.clone());
    bool verifierFailed = false;
    if (!veriton::runPassPipeline(ctx, *tMod, pipeline, err, verifierFailed)) {
      if (verifierFailed) {
        llvm::outs() << "CONFIRMED_INVALID_MLIR: " << err << "\n";
        return 1;
      }
      llvm::errs() << "EVAL_ERROR: " << err << "\n";
      return 2;
    }
    return compareModules(sMod, *tMod, /*skipDeletedPrivate=*/true);
  };

  if (InputFiles.size() == 2) {
    auto sMod = veriton::parseMLIRFile(ctx, InputFiles[0], err);
    if (!sMod) {
      llvm::errs() << "EVAL_ERROR: " << err << "\n";
      return 2;
    }
    auto tMod = veriton::parseMLIRFile(ctx, InputFiles[1], err);
    if (!tMod) {
      llvm::errs() << "EVAL_ERROR: " << err << "\n";
      return 2;
    }
    return compareModules(*sMod, *tMod);
  }

  if (!PassesArg.empty()) {
    auto sMod = veriton::parseMLIRFile(ctx, InputFiles[0], err);
    if (!sMod) {
      llvm::errs() << "EVAL_ERROR: " << err << "\n";
      return 2;
    }
    return compareWithPipeline(*sMod, PassesArg);
  }

  auto mod = veriton::parseMLIRFile(ctx, InputFiles[0], err);
  if (!mod) {
    llvm::errs() << "EVAL_ERROR: " << err << "\n";
    return 2;
  }
  Operation *sf = veriton::findFuncByName(*mod, "src");
  Operation *tf = veriton::findFuncByName(*mod, "tgt");
  if (sf && tf) {
    if (!FuncArg.empty()) {
      llvm::errs() << "EVAL_ERROR: cannot use --func in single-file @src/@tgt mode\n";
      return 2;
    }
    if (!validateArgIndices({{"src", sf}}))
      return 2;
    int rc = comparePair(sf, tf, "src => tgt", argMap, memInits, grid);
    if (rc == 0)
      llvm::outs() << "DISAGREE_EQUAL\n";
    return rc;
  }
  return compareWithPipeline(*mod, veriton::kDefaultPassPipeline);
}
