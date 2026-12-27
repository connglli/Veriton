// Independent Concrete MLIR Evaluator for Triton (Oracle #2).
// Deliberately shares ZERO symbolic execution or Z3 code with veriton-tv:
// parses MLIR via MLIR's real parser, executes ops on native CPU integers,
// llvm::APFloat (exact IEEE-754 f16/bf16/f32/f64/f8e5m2), and concrete byte maps.

#include "veriton/Common.h"
#include "RegisterTritonDialects.h"

#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Gluon/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

using namespace mlir;

namespace {

static llvm::cl::OptionCategory VeritonEvalCategory("Veriton-Eval Options");

static llvm::cl::list<std::string> InputFiles(llvm::cl::Positional,
                                              llvm::cl::desc("<input .mlir file(s)>"),
                                              llvm::cl::OneOrMore,
                                              llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<std::string> PassesArg(
    "passes", llvm::cl::desc("MLIR pass pipeline to run on input (e.g. 'triton-combine')"),
    llvm::cl::init(""), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<std::string> FuncArg(
    "func", llvm::cl::desc("Evaluate only the named function"),
    llvm::cl::init(""), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::list<std::string> ArgVals(
    "arg", llvm::cl::desc("Concrete arg assignment: <idx>=<val>"),
    llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<unsigned> UnrollArg(
    "unroll", llvm::cl::desc("Max loop unroll bound"),
    llvm::cl::init(8), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<unsigned> SrcUnrollArg(
    "src-unroll", llvm::cl::desc("Override loop unroll bound for source (0 = use --unroll)"),
    llvm::cl::init(0), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<unsigned> TgtUnrollArg(
    "tgt-unroll", llvm::cl::desc("Override loop unroll bound for target (0 = use --unroll)"),
    llvm::cl::init(0), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<bool> CheckAxisInfo(
    "check-axis-info", llvm::cl::desc("Verify concrete AxisInfo violation"),
    llvm::cl::init(false), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<bool> EvalSingle(
    "eval", llvm::cl::desc("Evaluate single function(s) concretely and print outcome/returns"),
    llvm::cl::init(false), llvm::cl::cat(VeritonEvalCategory));

struct CElem {
  bool poison = false;
  uint64_t bits = 0; // raw bit pattern (unsigned masked for int/ptr, IEEE bits for fp)
  bool anyZero = false; // true => FP zero may take either sign (fastmath<nsz>)
};

struct CTensor {
  llvm::SmallVector<int64_t, 4> shape;
  Type elemTy;
  std::vector<CElem> elems;
};

struct CMemDesc {
  int bufId = -1;
  llvm::SmallVector<int64_t, 4> shape;
  llvm::SmallVector<int64_t, 4> baseShape;
  Type elemTy;
  std::vector<int64_t> prefix;
  std::vector<int64_t> offsets;
  std::vector<int32_t> perm;
};

struct CBufferDesc {
  CElem base;
  CElem numRecords;
  Type elemTy;
};

struct CToken {};

using CVal = std::variant<CTensor, CMemDesc, CBufferDesc, CToken>;

struct CSharedBuf {
  llvm::SmallVector<int64_t, 4> shape;
  Type elemTy;
  std::vector<CElem> elems;
  bool alive = true;
};

struct CPendingAsync {
  int bufId = -1;
  std::vector<int64_t> idxs;
  std::vector<CElem> vals;
};

// Reuse zero-Z3 shape/type/indexing helpers from Common.h
static inline Type getElemTy(Type ty) { return veriton::getElemType(ty); }
static inline llvm::SmallVector<int64_t, 4> getShape(Type ty) { return veriton::getShapeVec(ty); }
static inline size_t numelOf(llvm::ArrayRef<int64_t> sh) { return veriton::numelFromShape(sh); }
static inline unsigned bitWidthOf(Type ty) { return veriton::mlirScalarBitWidth(ty); }
static inline unsigned byteWidthOf(Type ty) { return veriton::mlirScalarByteWidth(ty); }
using veriton::coordsFromFlat;
using veriton::flatFromCoords;

static bool isSupportedEvalType(Type ty) {
  if (!isa<IntegerType, IndexType, FloatType, triton::PointerType, RankedTensorType>(ty))
    return false;
  Type ety = getElemTy(ty);
  if (auto it = dyn_cast<IntegerType>(ety))
    return it.getWidth() <= 64;
  if (isa<FloatType>(ety))
    return isa<Float16Type, BFloat16Type, Float32Type, Float64Type, Float8E5M2Type>(ety);
  return isa<IndexType, triton::PointerType>(ety);
}
static uint64_t maskU(uint64_t v, unsigned bw) {
  return (bw >= 64) ? v : (v & ((1ULL << bw) - 1ULL));
}

static int64_t toS(uint64_t v, unsigned bw) {
  v = maskU(v, bw);
  if (bw >= 64) return static_cast<int64_t>(v);
  uint64_t sb = 1ULL << (bw - 1);
  return (v & sb) ? static_cast<int64_t>(v | (~0ULL << bw)) : static_cast<int64_t>(v);
}

static const llvm::fltSemantics &fpSem(Type ty) {
  if (isa<Float16Type>(ty)) return llvm::APFloat::IEEEhalf();
  if (isa<BFloat16Type>(ty)) return llvm::APFloat::BFloat();
  if (isa<Float32Type>(ty)) return llvm::APFloat::IEEEsingle();
  if (isa<Float64Type>(ty)) return llvm::APFloat::IEEEdouble();
  if (isa<Float8E5M2Type>(ty)) return llvm::APFloat::Float8E5M2();
  return llvm::APFloat::IEEEsingle();
}

static llvm::APFloat toAPF(uint64_t bits, Type ty) {
  return llvm::APFloat(fpSem(ty), llvm::APInt(bitWidthOf(ty), bits));
}

static uint64_t fromAPF(const llvm::APFloat &f) {
  return f.bitcastToAPInt().getZExtValue();
}

static uint64_t fromAPFCanon(const llvm::APFloat &f) {
  if (f.isNaN())
    return llvm::APFloat::getNaN(f.getSemantics()).bitcastToAPInt().getZExtValue();
  return fromAPF(f);
}

static bool elemEqual(const CElem &a, const CElem &b, Type ty) {
  if (a.poison || b.poison) return a.poison && b.poison;
  if (isa<FloatType>(ty)) {
    llvm::APFloat fa = toAPF(a.bits, ty);
    llvm::APFloat fb = toAPF(b.bits, ty);
    if (fa.isNaN() && fb.isNaN()) return true;
    return a.bits == b.bits;
  }
  return maskU(a.bits, bitWidthOf(ty)) == maskU(b.bits, bitWidthOf(ty));
}

static bool elemRefines(const CElem &src, const CElem &tgt, Type ty) {
  if (src.poison) return true;
  if (tgt.poison) return false;
  if (isa<FloatType>(ty)) {
    llvm::APFloat fa = toAPF(src.bits, ty);
    llvm::APFloat fb = toAPF(tgt.bits, ty);
    if (fa.isNaN() && fb.isNaN()) return true;
    if (fa.isZero() && fb.isZero()) {
      if (src.anyZero) return true;
      if (tgt.anyZero) return false;
    }
    return src.bits == tgt.bits;
  }
  return elemEqual(src, tgt, ty);
}

static std::string fmtElem(const CElem &e, Type ty) {
  if (e.poison) return "poison";
  std::ostringstream oss;
  if (isa<FloatType>(ty)) {
    llvm::APFloat f = toAPF(e.bits, ty);
    llvm::SmallVector<char, 32> s;
    f.toString(s);
    oss << std::string(s.data(), s.size()) << " (0x" << std::hex << e.bits << ")";
  } else {
    oss << "0x" << std::hex << maskU(e.bits, bitWidthOf(ty));
  }
  return oss.str();
}

// Parse a Z3 model atom (#x..., #b..., (_ +zero ...), (_ -zero ...), (_ NaN ...), (fp #b. #x. #b.), poison)
static CElem parseAtom(std::string s, Type ty) {
  auto trim = [](std::string x) {
    size_t a = x.find_first_not_of(" \t\r\n");
    size_t b = x.find_last_not_of(" \t\r\n");
    return (a == std::string::npos) ? "" : x.substr(a, b - a + 1);
  };
  s = trim(s);
  if (s == "poison") return CElem{true, 0};
  unsigned bw = bitWidthOf(ty);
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

static CTensor parseArgTensor(const std::string &raw, Type ty) {
  auto sh = getShape(ty);
  Type ety = getElemTy(ty);
  size_t n = numelOf(sh);
  if (sh.empty())
    return CTensor{sh, ety, {parseAtom(raw, ety)}};
  CTensor out{sh, ety, {}};
  std::string inner = raw;
  bool isList = (!inner.empty() && inner.front() == '[');
  if (isList) {
    inner.erase(inner.begin());
    if (!inner.empty() && inner.back() == ']') inner.pop_back();
  } else {
    out.elems.assign(n, parseAtom(raw, ety));
    return out;
  }
  // Split top-level commas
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

struct CVolEvent {
  uint64_t addr = 0;
  unsigned nbytes = 0;
  bool operator==(const CVolEvent &o) const { return addr == o.addr && nbytes == o.nbytes; }
  bool operator!=(const CVolEvent &o) const { return !(*this == o); }
};

struct EvalState {
  unsigned maxUnroll = 8;
  bool ub = false;
  std::string ubReason;
  bool boundHit = false;
  std::string err;

  std::unordered_map<uint64_t, std::pair<bool, uint8_t>> mem; // addr -> (poison, byte)
  std::set<uint64_t> readAddrs;
  std::set<uint64_t> writeAddrs;
  std::vector<CVolEvent> volEvents;
  std::map<int, CSharedBuf> smem;
  int nextBuf = 0;
  std::vector<CPendingAsync> curAsync;
  std::vector<std::vector<CPendingAsync>> pendingAsync;
  uint32_t progId[3] = {0, 0, 0};
  uint32_t numProgs[3] = {1, 1, 1};

  static uint8_t initByte(uint64_t a) {
    // Deterministic non-trivial initial memory content
    uint64_t h = a * 0x9e3779b97f4a7c15ULL;
    return static_cast<uint8_t>((h >> 24) ^ (h >> 8) ^ 0x5A);
  }

  void setUB(const std::string &why) {
    if (!ub) {
      ub = true;
      ubReason = why;
    }
  }

  CElem loadBytes(uint64_t addr, unsigned nb, Type ety) {
    uint64_t raw = 0;
    bool anyPoison = false;
    for (unsigned k = 0; k < nb; ++k) {
      uint64_t a = addr + k;
      readAddrs.insert(a);
      auto it = mem.find(a);
      uint8_t b = (it != mem.end()) ? it->second.second : initByte(a);
      if (it != mem.end() && it->second.first) anyPoison = true;
      raw |= static_cast<uint64_t>(b) << (8 * k);
    }
    if (anyPoison) return CElem{true, 0};
    return CElem{false, maskU(raw, bitWidthOf(ety))};
  }

  CElem loadVolatileBytes(uint64_t addr, unsigned nb, Type ety) {
    for (unsigned k = 0; k < nb; ++k)
      readAddrs.insert(addr + k);
    size_t seqIdx = volEvents.size();
    volEvents.push_back(CVolEvent{addr, nb});
    uint64_t h = (seqIdx + 1) * 0x9e3779b97f4a7c15ULL ^ (addr * 0xbf58476d1ce4e5b9ULL);
    return CElem{false, maskU(h, bitWidthOf(ety))};
  }

  void storeBytes(uint64_t addr, const CElem &e, Type ety) {
    unsigned nb = byteWidthOf(ety);
    uint64_t raw = maskU(e.bits, bitWidthOf(ety));
    for (unsigned k = 0; k < nb; ++k) {
      uint64_t a = addr + k;
      writeAddrs.insert(a);
      mem[a] = {e.poison, static_cast<uint8_t>((raw >> (8 * k)) & 0xFF)};
    }
  }

  bool hasPendingWrite(int bid) const {
    for (const auto &c : curAsync) if (c.bufId == bid) return true;
    for (const auto &g : pendingAsync)
      for (const auto &c : g) if (c.bufId == bid) return true;
    return false;
  }
};

static std::vector<int64_t> resolveMD(const CMemDesc &md) {
  size_t n = numelOf(md.shape);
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
    for (size_t d = 0; d < br; ++d) idx += full[d] * strides[d];
    out.push_back(idx);
  }
  return out;
}

class ConcreteExec {
public:
  explicit ConcreteExec(EvalState &st) : st_(st) {}

  bool execFunc(Operation *fn, const std::vector<CVal> &args,
                std::vector<CVal> &rets, llvm::DenseMap<Value, CVal> *rec = nullptr) {
    Region &body = fn->getRegion(0);
    Block *cur = &body.front();
    llvm::DenseMap<Value, CVal> env;
    for (size_t i = 0; i < cur->getNumArguments() && i < args.size(); ++i) {
      env[cur->getArgument(i)] = args[i];
      if (rec) (*rec)[cur->getArgument(i)] = args[i];
    }
    unsigned steps = 0;
    while (cur) {
      if (++steps > st_.maxUnroll * 4 + 32) {
        st_.boundHit = true;
        return true;
      }
      Block *nextBlk = nullptr;
      for (Operation &op : *cur) {
        if (isa<triton::ReturnOp, func::ReturnOp, scf::YieldOp>(op)) {
          rets.clear();
          for (Value v : op.getOperands()) rets.push_back(env[v]);
          return true;
        }
        if (auto br = dyn_cast<cf::BranchOp>(op)) {
          nextBlk = br.getDest();
          std::vector<CVal> vals;
          for (Value v : br.getDestOperands()) vals.push_back(env[v]);
          for (size_t i = 0; i < nextBlk->getNumArguments(); ++i)
            env[nextBlk->getArgument(i)] = vals[i];
          break;
        }
        if (auto cbr = dyn_cast<cf::CondBranchOp>(op)) {
          CElem c = std::get<CTensor>(env[cbr.getCondition()]).elems[0];
          if (c.poison) { st_.setUB("cond_br on poison"); return true; }
          bool take = (c.bits & 1) != 0;
          nextBlk = take ? cbr.getTrueDest() : cbr.getFalseDest();
          auto ops = take ? cbr.getTrueDestOperands() : cbr.getFalseDestOperands();
          std::vector<CVal> vals;
          for (Value v : ops) vals.push_back(env[v]);
          for (size_t i = 0; i < nextBlk->getNumArguments(); ++i)
            env[nextBlk->getArgument(i)] = vals[i];
          break;
        }
        if (!execOp(op, env, rec)) return false;
        if (st_.ub || st_.boundHit) return true;
      }
      cur = nextBlk;
    }
    return true;
  }

private:
  bool execBlock(Block &blk, llvm::DenseMap<Value, CVal> &env,
                 std::vector<CVal> &yielded, llvm::DenseMap<Value, CVal> *rec) {
    for (Operation &op : blk) {
      if (isa<triton::ReturnOp, func::ReturnOp, scf::YieldOp, scf::ConditionOp,
              triton::ReduceReturnOp, triton::ScanReturnOp>(op)) {
        yielded.clear();
        for (Value v : op.getOperands()) yielded.push_back(env[v]);
        return true;
      }
      if (!execOp(op, env, rec)) return false;
      if (st_.ub || st_.boundHit) return true;
    }
    return true;
  }

  bool execOp(Operation &op, llvm::DenseMap<Value, CVal> &env,
              llvm::DenseMap<Value, CVal> *rec) {
    for (Type rty : op.getResultTypes()) {
      Type ety = getElemTy(rty);
      if (auto it = dyn_cast<IntegerType>(ety); it && it.getWidth() > 64) {
        st_.err = "Unsupported integer width > 64";
        return false;
      }
    }
    auto setR = [&](unsigned idx, CVal v) {
      Value res = op.getResult(idx);
      env[res] = v;
      if (rec) (*rec)[res] = std::move(v);
    };

    if (auto o = dyn_cast<arith::ConstantOp>(op)) {
      Type rty = o.getType(), ety = getElemTy(rty);
      auto sh = getShape(rty);
      CTensor tv{sh, ety, {}};
      Attribute attr = o.getValue();
      if (auto ia = dyn_cast<IntegerAttr>(attr)) {
        tv.elems.push_back({false, maskU(ia.getValue().getZExtValue(), bitWidthOf(ety))});
      } else if (auto fa = dyn_cast<FloatAttr>(attr)) {
        tv.elems.push_back({false, fromAPF(fa.getValue())});
      } else if (auto da = dyn_cast<DenseElementsAttr>(attr)) {
        size_t n = numelOf(sh);
        if (da.isSplat()) {
          uint64_t b = isa<FloatType>(ety)
                           ? fromAPF(da.getSplatValue<llvm::APFloat>())
                           : maskU(da.getSplatValue<llvm::APInt>().getZExtValue(), bitWidthOf(ety));
          tv.elems.assign(n, {false, b});
        } else if (isa<FloatType>(ety)) {
          for (const auto &f : da.getValues<llvm::APFloat>()) tv.elems.push_back({false, fromAPF(f)});
        } else {
          for (const auto &ap : da.getValues<llvm::APInt>())
            tv.elems.push_back({false, maskU(ap.getZExtValue(), bitWidthOf(ety))});
        }
      } else { st_.err = "Unsupported constant attr"; return false; }
      setR(0, std::move(tv));
      return true;
    }

    if (auto o = dyn_cast<ub::PoisonOp>(op)) {
      Type rty = o.getType();
      auto sh = getShape(rty);
      setR(0, CTensor{sh, getElemTy(rty), std::vector<CElem>(numelOf(sh), {true, 0})});
      return true;
    }

    // Integer binary ops
    auto runIntBin = [&](auto fn, bool divPoisonUB = false) -> bool {
      const auto &a = std::get<CTensor>(env[op.getOperand(0)]);
      const auto &b = std::get<CTensor>(env[op.getOperand(1)]);
      unsigned bw = bitWidthOf(a.elemTy);
      CTensor out{a.shape, a.elemTy, {}};
      out.elems.reserve(a.elems.size());
      for (size_t i = 0; i < a.elems.size(); ++i) {
        if (divPoisonUB && b.elems[i].poison) { st_.setUB("division by poison"); return true; }
        if (a.elems[i].poison || b.elems[i].poison) { out.elems.push_back({true, 0}); continue; }
        CElem r = fn(maskU(a.elems[i].bits, bw), maskU(b.elems[i].bits, bw), bw);
        if (st_.ub) return true;
        out.elems.push_back(r);
      }
      setR(0, std::move(out));
      return true;
    };

    if (auto o = dyn_cast<arith::AddIOp>(op)) {
      bool nsw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nsw);
      bool nuw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nuw);
      return runIntBin([&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
        llvm::APInt ax(bw, x), ay(bw, y);
        bool ovS = false, ovU = false;
        llvm::APInt r = ax.sadd_ov(ay, ovS);
        (void)ax.uadd_ov(ay, ovU);
        if ((nsw && ovS) || (nuw && ovU)) return {true, 0};
        return {false, r.getZExtValue()};
      });
    }
    if (auto o = dyn_cast<arith::SubIOp>(op)) {
      bool nsw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nsw);
      bool nuw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nuw);
      return runIntBin([&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
        llvm::APInt ax(bw, x), ay(bw, y);
        bool ovS = false, ovU = false;
        llvm::APInt r = ax.ssub_ov(ay, ovS);
        (void)ax.usub_ov(ay, ovU);
        if ((nsw && ovS) || (nuw && ovU)) return {true, 0};
        return {false, r.getZExtValue()};
      });
    }
    if (auto o = dyn_cast<arith::MulIOp>(op)) {
      bool nsw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nsw);
      bool nuw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nuw);
      return runIntBin([&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
        llvm::APInt ax(bw, x), ay(bw, y);
        bool ovS = false, ovU = false;
        llvm::APInt r = ax.smul_ov(ay, ovS);
        (void)ax.umul_ov(ay, ovU);
        if ((nsw && ovS) || (nuw && ovU)) return {true, 0};
        return {false, r.getZExtValue()};
      });
    }
    if (isa<arith::DivSIOp, arith::RemSIOp, arith::CeilDivSIOp, arith::FloorDivSIOp>(op)) {
      bool exact = isa<arith::DivSIOp>(op) && cast<arith::DivSIOp>(op).getIsExact();
      return runIntBin([&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
        llvm::APInt ax(bw, x), ay(bw, y);
        if (ay.isZero() || (ax.isMinSignedValue() && ay.isAllOnes())) {
          st_.setUB("signed division UB");
          return {true, 0};
        }
        llvm::APInt q = ax.sdiv(ay), r = ax.srem(ay);
        if (isa<arith::DivSIOp>(op)) return {exact && !r.isZero(), q.getZExtValue()};
        if (isa<arith::RemSIOp>(op)) return {false, r.getZExtValue()};
        if (isa<arith::CeilDivSIOp>(op)) {
          if (!r.isZero() && (ax.isNonNegative() == ay.isNonNegative())) q += 1;
          return {false, q.getZExtValue()};
        }
        if (!r.isZero() && (ax.isNonNegative() != ay.isNonNegative())) q -= 1;
        return {false, q.getZExtValue()};
      }, /*divPoisonUB=*/true);
    }
    if (isa<arith::DivUIOp, arith::RemUIOp, arith::CeilDivUIOp>(op)) {
      bool exact = isa<arith::DivUIOp>(op) && cast<arith::DivUIOp>(op).getIsExact();
      return runIntBin([&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
        if (y == 0) { st_.setUB("unsigned division by zero"); return {true, 0}; }
        llvm::APInt ax(bw, x), ay(bw, y);
        if (isa<arith::DivUIOp>(op)) {
          llvm::APInt r = ax.urem(ay);
          return {exact && !r.isZero(), ax.udiv(ay).getZExtValue()};
        }
        if (isa<arith::RemUIOp>(op)) return {false, ax.urem(ay).getZExtValue()};
        llvm::APInt q = ax.udiv(ay), r = ax.urem(ay);
        if (!r.isZero()) q += 1;
        return {false, q.getZExtValue()};
      }, /*divPoisonUB=*/true);
    }
    if (isa<arith::AndIOp>(op)) return runIntBin([](uint64_t x, uint64_t y, unsigned) { return CElem{false, x & y}; });
    if (isa<arith::OrIOp>(op))  return runIntBin([](uint64_t x, uint64_t y, unsigned) { return CElem{false, x | y}; });
    if (isa<arith::XOrIOp>(op)) return runIntBin([](uint64_t x, uint64_t y, unsigned) { return CElem{false, x ^ y}; });
    if (auto o = dyn_cast<arith::ShLIOp>(op)) {
      bool nsw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nsw);
      bool nuw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nuw);
      return runIntBin([&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
        if (y >= bw) return {true, 0};
        llvm::APInt ax(bw, x), ay(bw, y), r = ax.shl(ay);
        if ((nsw && r.ashr(ay) != ax) || (nuw && r.lshr(ay) != ax)) return {true, 0};
        return {false, r.getZExtValue()};
      });
    }
    if (auto o = dyn_cast<arith::ShRSIOp>(op)) {
      bool exact = o.getIsExact();
      return runIntBin([&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
        if (y >= bw) return {true, 0};
        llvm::APInt ax(bw, x), r = ax.ashr(y);
        return {exact && r.shl(y) != ax, r.getZExtValue()};
      });
    }
    if (auto o = dyn_cast<arith::ShRUIOp>(op)) {
      bool exact = o.getIsExact();
      return runIntBin([&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
        if (y >= bw) return {true, 0};
        llvm::APInt ax(bw, x), r = ax.lshr(y);
        return {exact && r.shl(y) != ax, r.getZExtValue()};
      });
    }
    if (isa<arith::MinSIOp>(op)) return runIntBin([](uint64_t x, uint64_t y, unsigned bw) { return CElem{false, toS(x, bw) < toS(y, bw) ? x : y}; });
    if (isa<arith::MaxSIOp>(op)) return runIntBin([](uint64_t x, uint64_t y, unsigned bw) { return CElem{false, toS(x, bw) > toS(y, bw) ? x : y}; });
    if (isa<arith::MinUIOp>(op)) return runIntBin([](uint64_t x, uint64_t y, unsigned) { return CElem{false, x < y ? x : y}; });
    if (isa<arith::MaxUIOp>(op)) return runIntBin([](uint64_t x, uint64_t y, unsigned) { return CElem{false, x > y ? x : y}; });
    if (isa<triton::MulhiUIOp>(op)) return runIntBin([](uint64_t x, uint64_t y, unsigned bw) {
      llvm::APInt p = llvm::APInt(bw, x).zext(2 * bw) * llvm::APInt(bw, y).zext(2 * bw);
      return CElem{false, p.extractBits(bw, bw).getZExtValue()};
    });

    auto fmfViol = [](arith::FastMathFlags fmf, const llvm::APFloat &f) -> bool {
      if (arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nnan) && f.isNaN()) return true;
      if (arith::bitEnumContainsAny(fmf, arith::FastMathFlags::ninf) && f.isInfinity()) return true;
      return false;
    };

    // FP binary ops using exact llvm::APFloat IEEE-754 arithmetic
    auto runFPBin = [&](arith::FastMathFlags fmf, auto fn) -> bool {
      const auto &a = std::get<CTensor>(env[op.getOperand(0)]);
      const auto &b = std::get<CTensor>(env[op.getOperand(1)]);
      bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
      CTensor out{a.shape, a.elemTy, {}};
      for (size_t i = 0; i < a.elems.size(); ++i) {
        if (a.elems[i].poison || b.elems[i].poison) { out.elems.push_back({true, 0}); continue; }
        llvm::APFloat fa = toAPF(a.elems[i].bits, a.elemTy);
        llvm::APFloat fb = toAPF(b.elems[i].bits, a.elemTy);
        llvm::APFloat fr = fn(fa, fb);
        if (fmfViol(fmf, fa) || fmfViol(fmf, fb) || fmfViol(fmf, fr)) {
          out.elems.push_back({true, 0});
          continue;
        }
        out.elems.push_back({false, fromAPFCanon(fr), hasNsz && fr.isZero()});
      }
      setR(0, std::move(out));
      return true;
    };
    auto runFPMinMax = [&](arith::FastMathFlags fmf, auto fn) -> bool {
      const auto &a = std::get<CTensor>(env[op.getOperand(0)]);
      const auto &b = std::get<CTensor>(env[op.getOperand(1)]);
      bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
      CTensor out{a.shape, a.elemTy, {}};
      for (size_t i = 0; i < a.elems.size(); ++i) {
        if (a.elems[i].poison || b.elems[i].poison) { out.elems.push_back({true, 0}); continue; }
        llvm::APFloat fa = toAPF(a.elems[i].bits, a.elemTy);
        llvm::APFloat fb = toAPF(b.elems[i].bits, a.elemTy);
        llvm::APFloat fr = fn(fa, fb);
        if (fmfViol(fmf, fa) || fmfViol(fmf, fb) || fmfViol(fmf, fr)) {
          out.elems.push_back({true, 0});
          continue;
        }
        bool az = false;
        if (fr.isZero()) {
          bool aZ = fa.isZero(), bZ = fb.isZero();
          if (aZ && bZ)
            az = a.elems[i].anyZero || b.elems[i].anyZero ||
                 (hasNsz && (fa.isNegative() != fb.isNegative()));
          else if (aZ)
            az = a.elems[i].anyZero;
          else if (bZ)
            az = b.elems[i].anyZero;
        }
        out.elems.push_back({false, fromAPFCanon(fr), az});
      }
      setR(0, std::move(out));
      return true;
    };
    if (auto o = dyn_cast<arith::AddFOp>(op)) return runFPBin(o.getFastmath(), [](llvm::APFloat a, const llvm::APFloat &b) { a.add(b, llvm::APFloat::rmNearestTiesToEven); return a; });
    if (auto o = dyn_cast<arith::SubFOp>(op)) return runFPBin(o.getFastmath(), [](llvm::APFloat a, const llvm::APFloat &b) { a.subtract(b, llvm::APFloat::rmNearestTiesToEven); return a; });
    if (auto o = dyn_cast<arith::MulFOp>(op)) return runFPBin(o.getFastmath(), [](llvm::APFloat a, const llvm::APFloat &b) { a.multiply(b, llvm::APFloat::rmNearestTiesToEven); return a; });
    if (auto o = dyn_cast<arith::DivFOp>(op)) return runFPBin(o.getFastmath(), [](llvm::APFloat a, const llvm::APFloat &b) { a.divide(b, llvm::APFloat::rmNearestTiesToEven); return a; });
    if (isa<triton::PreciseDivFOp>(op)) return runFPBin(arith::FastMathFlags::none, [](llvm::APFloat a, const llvm::APFloat &b) { a.divide(b, llvm::APFloat::rmNearestTiesToEven); return a; });
    if (auto o = dyn_cast<arith::RemFOp>(op)) return runFPBin(o.getFastmath(), [](llvm::APFloat a, const llvm::APFloat &b) { a.mod(b); return a; });
    if (auto o = dyn_cast<arith::MinimumFOp>(op)) return runFPMinMax(o.getFastmath(), [](const llvm::APFloat &a, const llvm::APFloat &b) { return llvm::minimum(a, b); });
    if (auto o = dyn_cast<arith::MaximumFOp>(op)) return runFPMinMax(o.getFastmath(), [](const llvm::APFloat &a, const llvm::APFloat &b) { return llvm::maximum(a, b); });
    if (auto o = dyn_cast<arith::MinNumFOp>(op)) return runFPMinMax(o.getFastmath(), [](const llvm::APFloat &a, const llvm::APFloat &b) { return llvm::minnum(a, b); });
    if (auto o = dyn_cast<arith::MaxNumFOp>(op)) return runFPMinMax(o.getFastmath(), [](const llvm::APFloat &a, const llvm::APFloat &b) { return llvm::maxnum(a, b); });
    if (auto o = dyn_cast<arith::NegFOp>(op)) {
      const auto &a = std::get<CTensor>(env[o.getOperand()]);
      auto fmf = o.getFastmath();
      bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
      CTensor out{a.shape, a.elemTy, {}};
      for (const auto &e : a.elems) {
        if (e.poison) { out.elems.push_back({true, 0}); continue; }
        llvm::APFloat fa = toAPF(e.bits, a.elemTy);
        llvm::APFloat fr = -fa;
        if (fmfViol(fmf, fa) || fmfViol(fmf, fr))
          out.elems.push_back({true, 0});
        else
          out.elems.push_back({false, fromAPF(fr), hasNsz ? fr.isZero() : e.anyZero});
      }
      setR(0, std::move(out));
      return true;
    }

    if (auto o = dyn_cast<arith::CmpIOp>(op)) {
      const auto &a = std::get<CTensor>(env[o.getLhs()]);
      const auto &b = std::get<CTensor>(env[o.getRhs()]);
      unsigned bw = bitWidthOf(a.elemTy);
      CTensor out{a.shape, getElemTy(o.getType()), {}};
      for (size_t i = 0; i < a.elems.size(); ++i) {
        if (a.elems[i].poison || b.elems[i].poison) { out.elems.push_back({true, 0}); continue; }
        uint64_t ua = maskU(a.elems[i].bits, bw), ub = maskU(b.elems[i].bits, bw);
        int64_t sa = toS(ua, bw), sb = toS(ub, bw);
        bool r = false;
        switch (o.getPredicate()) {
        case arith::CmpIPredicate::eq: r = ua == ub; break;
        case arith::CmpIPredicate::ne: r = ua != ub; break;
        case arith::CmpIPredicate::slt: r = sa < sb; break;
        case arith::CmpIPredicate::sle: r = sa <= sb; break;
        case arith::CmpIPredicate::sgt: r = sa > sb; break;
        case arith::CmpIPredicate::sge: r = sa >= sb; break;
        case arith::CmpIPredicate::ult: r = ua < ub; break;
        case arith::CmpIPredicate::ule: r = ua <= ub; break;
        case arith::CmpIPredicate::ugt: r = ua > ub; break;
        case arith::CmpIPredicate::uge: r = ua >= ub; break;
        }
        out.elems.push_back({false, r ? 1ULL : 0ULL});
      }
      setR(0, std::move(out));
      return true;
    }

    if (auto o = dyn_cast<arith::CmpFOp>(op)) {
      const auto &a = std::get<CTensor>(env[o.getLhs()]);
      const auto &b = std::get<CTensor>(env[o.getRhs()]);
      auto fmf = o.getFastmath();
      CTensor out{a.shape, getElemTy(o.getType()), {}};
      for (size_t i = 0; i < a.elems.size(); ++i) {
        if (a.elems[i].poison || b.elems[i].poison) { out.elems.push_back({true, 0}); continue; }
        llvm::APFloat fa = toAPF(a.elems[i].bits, a.elemTy);
        llvm::APFloat fb = toAPF(b.elems[i].bits, a.elemTy);
        if (fmfViol(fmf, fa) || fmfViol(fmf, fb)) { out.elems.push_back({true, 0}); continue; }
        auto cmp = fa.compare(fb);
        bool uno = (cmp == llvm::APFloat::cmpUnordered);
        bool eq = (cmp == llvm::APFloat::cmpEqual);
        bool lt = (cmp == llvm::APFloat::cmpLessThan);
        bool gt = (cmp == llvm::APFloat::cmpGreaterThan);
        bool r = false;
        switch (o.getPredicate()) {
        case arith::CmpFPredicate::AlwaysFalse: r = false; break;
        case arith::CmpFPredicate::AlwaysTrue: r = true; break;
        case arith::CmpFPredicate::ORD: r = !uno; break;
        case arith::CmpFPredicate::UNO: r = uno; break;
        case arith::CmpFPredicate::OEQ: r = eq; break;
        case arith::CmpFPredicate::OGT: r = gt; break;
        case arith::CmpFPredicate::OGE: r = gt || eq; break;
        case arith::CmpFPredicate::OLT: r = lt; break;
        case arith::CmpFPredicate::OLE: r = lt || eq; break;
        case arith::CmpFPredicate::ONE: r = !uno && !eq; break;
        case arith::CmpFPredicate::UEQ: r = uno || eq; break;
        case arith::CmpFPredicate::UGT: r = uno || gt; break;
        case arith::CmpFPredicate::UGE: r = uno || gt || eq; break;
        case arith::CmpFPredicate::ULT: r = uno || lt; break;
        case arith::CmpFPredicate::ULE: r = uno || lt || eq; break;
        case arith::CmpFPredicate::UNE: r = uno || !eq; break;
        }
        out.elems.push_back({false, r ? 1ULL : 0ULL});
      }
      setR(0, std::move(out));
      return true;
    }

    if (auto o = dyn_cast<arith::SelectOp>(op)) {
      const auto &c = std::get<CTensor>(env[o.getCondition()]);
      const auto &t = std::get<CTensor>(env[o.getTrueValue()]);
      const auto &f = std::get<CTensor>(env[o.getFalseValue()]);
      CTensor out{t.shape, t.elemTy, {}};
      for (size_t i = 0; i < t.elems.size(); ++i) {
        const CElem &ec = (c.elems.size() == 1) ? c.elems[0] : c.elems[i];
        out.elems.push_back(ec.poison ? CElem{true, 0} : ((ec.bits & 1) ? t.elems[i] : f.elems[i]));
      }
      setR(0, std::move(out));
      return true;
    }

    if (isa<arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp,
            arith::IndexCastOp, arith::IndexCastUIOp>(op)) {
      const auto &a = std::get<CTensor>(env[op.getOperand(0)]);
      Type dstEt = getElemTy(op.getResult(0).getType());
      unsigned sbw = bitWidthOf(a.elemTy), dbw = bitWidthOf(dstEt);
      bool isU = isa<arith::ExtUIOp, arith::IndexCastUIOp>(op);
      bool nneg = isa<arith::ExtUIOp>(op) && cast<arith::ExtUIOp>(op).getNonNeg();
      bool truncNsw = false, truncNuw = false;
      if (auto to = dyn_cast<arith::TruncIOp>(op)) {
        auto fl = to.getOverflowFlags();
        truncNsw = arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nsw);
        truncNuw = arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nuw);
      }
      CTensor out{a.shape, dstEt, {}};
      for (const auto &e : a.elems) {
        if (e.poison) { out.elems.push_back({true, 0}); continue; }
        uint64_t srcU = maskU(e.bits, sbw);
        if (nneg && toS(srcU, sbw) < 0) { out.elems.push_back({true, 0}); continue; }
        if (dbw < sbw) {
          uint64_t v = maskU(srcU, dbw);
          if (truncNuw && v != srcU) { out.elems.push_back({true, 0}); continue; }
          if (truncNsw && maskU(static_cast<uint64_t>(toS(v, dbw)), sbw) != srcU) { out.elems.push_back({true, 0}); continue; }
          out.elems.push_back({false, v});
        } else {
          uint64_t v = (dbw > sbw) ? (isU ? srcU : maskU(static_cast<uint64_t>(toS(srcU, sbw)), dbw))
                                   : srcU;
          out.elems.push_back({false, v});
        }
      }
      setR(0, std::move(out));
      return true;
    }

    if (isa<arith::BitcastOp, triton::BitcastOp, triton::IntToPtrOp, triton::PtrToIntOp>(op)) {
      const auto &a = std::get<CTensor>(env[op.getOperand(0)]);
      Type rty = op.getResult(0).getType(), dstEt = getElemTy(rty);
      unsigned dbw = bitWidthOf(dstEt);
      CTensor out{getShape(rty), dstEt, {}};
      for (const auto &e : a.elems)
        out.elems.push_back(e.poison ? CElem{true, 0} : CElem{false, maskU(e.bits, dbw)});
      setR(0, std::move(out));
      return true;
    }

    if (isa<arith::ExtFOp, arith::TruncFOp, triton::FpToFpOp>(op)) {
      const auto &a = std::get<CTensor>(env[op.getOperand(0)]);
      Type dstEt = getElemTy(op.getResult(0).getType());
      auto rm = llvm::APFloat::rmNearestTiesToEven;
      arith::FastMathFlags fmf = arith::FastMathFlags::none;
      if (auto eo = dyn_cast<arith::ExtFOp>(op)) fmf = eo.getFastmath().value_or(arith::FastMathFlags::none);
      else if (auto to = dyn_cast<arith::TruncFOp>(op)) fmf = to.getFastmath().value_or(arith::FastMathFlags::none);
      else if (auto f2f = dyn_cast<triton::FpToFpOp>(op))
        if (f2f.getRounding() && *f2f.getRounding() == triton::RoundingMode::RTZ)
          rm = llvm::APFloat::rmTowardZero;
      CTensor out{a.shape, dstEt, {}};
      for (const auto &e : a.elems) {
        if (e.poison) { out.elems.push_back({true, 0}); continue; }
        llvm::APFloat orig = toAPF(e.bits, a.elemTy);
        llvm::APFloat f = orig;
        bool loses = false;
        f.convert(fpSem(dstEt), rm, &loses);
        bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
        out.elems.push_back((fmfViol(fmf, orig) || fmfViol(fmf, f))
                                ? CElem{true, 0}
                                : CElem{false, fromAPFCanon(f), hasNsz && f.isZero()});
      }
      setR(0, std::move(out));
      return true;
    }

    if (isa<arith::SIToFPOp, arith::UIToFPOp>(op)) {
      const auto &a = std::get<CTensor>(env[op.getOperand(0)]);
      Type dstEt = getElemTy(op.getResult(0).getType());
      unsigned sbw = bitWidthOf(a.elemTy);
      bool isS = isa<arith::SIToFPOp>(op);
      bool nneg = isa<arith::UIToFPOp>(op) && cast<arith::UIToFPOp>(op).getNonNeg();
      CTensor out{a.shape, dstEt, {}};
      for (const auto &e : a.elems) {
        if (e.poison) { out.elems.push_back({true, 0}); continue; }
        if (nneg && toS(maskU(e.bits, sbw), sbw) < 0) { out.elems.push_back({true, 0}); continue; }
        llvm::APFloat f(fpSem(dstEt));
        f.convertFromAPInt(llvm::APInt(sbw, e.bits), isS, llvm::APFloat::rmNearestTiesToEven);
        out.elems.push_back({false, fromAPF(f)});
      }
      setR(0, std::move(out));
      return true;
    }

    if (isa<arith::FPToSIOp, arith::FPToUIOp>(op)) {
      const auto &a = std::get<CTensor>(env[op.getOperand(0)]);
      Type dstEt = getElemTy(op.getResult(0).getType());
      unsigned dbw = bitWidthOf(dstEt);
      bool isS = isa<arith::FPToSIOp>(op);
      CTensor out{a.shape, dstEt, {}};
      for (const auto &e : a.elems) {
        if (e.poison) { out.elems.push_back({true, 0}); continue; }
        llvm::APFloat f = toAPF(e.bits, a.elemTy);
        if (f.isNaN() || f.isInfinity()) { out.elems.push_back({true, 0}); continue; }
        llvm::APSInt res(dbw, !isS);
        bool isExact = false;
        auto status = f.convertToInteger(res, llvm::APFloat::rmTowardZero, &isExact);
        if (status & llvm::APFloat::opInvalidOp) { out.elems.push_back({true, 0}); continue; }
        out.elems.push_back({false, maskU(res.getZExtValue(), dbw)});
      }
      setR(0, std::move(out));
      return true;
    }

    // ---- Math ops ----
    if (isa<math::AbsIOp>(op)) {
      const auto &a = std::get<CTensor>(env[op.getOperand(0)]);
      unsigned bw = bitWidthOf(a.elemTy);
      CTensor out{a.shape, a.elemTy, {}};
      for (const auto &e : a.elems) {
        if (e.poison) { out.elems.push_back({true, 0}); continue; }
        int64_t s = toS(e.bits, bw);
        out.elems.push_back({false, maskU(s < 0 ? static_cast<uint64_t>(-s) : e.bits, bw)});
      }
      setR(0, std::move(out));
      return true;
    }
    if (auto o = dyn_cast<math::AbsFOp>(op)) {
      const auto &a = std::get<CTensor>(env[o.getOperand()]);
      auto fmf = o.getFastmath();
      bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
      CTensor out{a.shape, a.elemTy, {}};
      for (const auto &e : a.elems) {
        if (e.poison) { out.elems.push_back({true, 0}); continue; }
        llvm::APFloat fa = toAPF(e.bits, a.elemTy);
        llvm::APFloat fr = llvm::abs(fa);
        out.elems.push_back((fmfViol(fmf, fa) || fmfViol(fmf, fr))
                                ? CElem{true, 0}
                                : CElem{false, fromAPF(fr), hasNsz && fr.isZero()});
      }
      setR(0, std::move(out));
      return true;
    }
    if (auto o = dyn_cast<math::FmaOp>(op)) {
      const auto &a = std::get<CTensor>(env[o.getA()]);
      const auto &b = std::get<CTensor>(env[o.getB()]);
      const auto &c = std::get<CTensor>(env[o.getC()]);
      auto fmf = o.getFastmath();
      bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
      auto rm = llvm::APFloat::rmNearestTiesToEven;
      if (auto rmode = o.getRoundingmode()) {
        switch (*rmode) {
        case arith::RoundingMode::toward_zero: rm = llvm::APFloat::rmTowardZero; break;
        case arith::RoundingMode::downward: rm = llvm::APFloat::rmTowardNegative; break;
        case arith::RoundingMode::upward: rm = llvm::APFloat::rmTowardPositive; break;
        case arith::RoundingMode::to_nearest_away: rm = llvm::APFloat::rmNearestTiesToAway; break;
        default: rm = llvm::APFloat::rmNearestTiesToEven; break;
        }
      }
      CTensor out{a.shape, a.elemTy, {}};
      for (size_t i = 0; i < a.elems.size(); ++i) {
        if (a.elems[i].poison || b.elems[i].poison || c.elems[i].poison) { out.elems.push_back({true, 0}); continue; }
        llvm::APFloat fa = toAPF(a.elems[i].bits, a.elemTy);
        llvm::APFloat fb = toAPF(b.elems[i].bits, a.elemTy);
        llvm::APFloat fc = toAPF(c.elems[i].bits, a.elemTy);
        llvm::APFloat fr = fa;
        fr.fusedMultiplyAdd(fb, fc, rm);
        if (fmfViol(fmf, fa) || fmfViol(fmf, fb) || fmfViol(fmf, fc) || fmfViol(fmf, fr))
          out.elems.push_back({true, 0});
        else
          out.elems.push_back({false, fromAPFCanon(fr), hasNsz && fr.isZero()});
      }
      setR(0, std::move(out));
      return true;
    }
    if (isa<math::FloorOp, math::CeilOp, math::TruncOp, math::RoundOp, math::RoundEvenOp>(op)) {
      const auto &a = std::get<CTensor>(env[op.getOperand(0)]);
      arith::FastMathFlags fmf = arith::FastMathFlags::none;
      if (auto fo = dyn_cast<math::FloorOp>(op)) fmf = fo.getFastmath();
      else if (auto co = dyn_cast<math::CeilOp>(op)) fmf = co.getFastmath();
      else if (auto to = dyn_cast<math::TruncOp>(op)) fmf = to.getFastmath();
      else if (auto ro = dyn_cast<math::RoundOp>(op)) fmf = ro.getFastmath();
      else if (auto reo = dyn_cast<math::RoundEvenOp>(op)) fmf = reo.getFastmath();
      bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
      auto rm = isa<math::FloorOp>(op) ? llvm::APFloat::rmTowardNegative
                : isa<math::CeilOp>(op) ? llvm::APFloat::rmTowardPositive
                : isa<math::TruncOp>(op) ? llvm::APFloat::rmTowardZero
                : isa<math::RoundOp>(op) ? llvm::APFloat::rmNearestTiesToAway
                : llvm::APFloat::rmNearestTiesToEven;
      CTensor out{a.shape, a.elemTy, {}};
      for (const auto &e : a.elems) {
        if (e.poison) { out.elems.push_back({true, 0}); continue; }
        llvm::APFloat orig = toAPF(e.bits, a.elemTy);
        llvm::APFloat f = orig;
        f.roundToIntegral(rm);
        if (fmfViol(fmf, orig) || fmfViol(fmf, f))
          out.elems.push_back({true, 0});
        else
          out.elems.push_back({false, fromAPFCanon(f), hasNsz && f.isZero()});
      }
      setR(0, std::move(out));
      return true;
    }
    if (auto o = dyn_cast<math::CopySignOp>(op)) {
      const auto &a = std::get<CTensor>(env[o.getLhs()]);
      const auto &b = std::get<CTensor>(env[o.getRhs()]);
      auto fmf = o.getFastmath();
      bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
      CTensor out{a.shape, a.elemTy, {}};
      for (size_t i = 0; i < a.elems.size(); ++i) {
        if (a.elems[i].poison || b.elems[i].poison) { out.elems.push_back({true, 0}); continue; }
        llvm::APFloat fa = toAPF(a.elems[i].bits, a.elemTy);
        llvm::APFloat fb = toAPF(b.elems[i].bits, a.elemTy);
        llvm::APFloat fr = fa;
        fr.copySign(fb);
        if (fmfViol(fmf, fa) || fmfViol(fmf, fb) || fmfViol(fmf, fr))
          out.elems.push_back({true, 0});
        else
          out.elems.push_back({false, fromAPF(fr), hasNsz && fr.isZero()});
      }
      setR(0, std::move(out));
      return true;
    }
    if (isa<math::CountLeadingZerosOp, math::CountTrailingZerosOp, math::CtPopOp>(op)) {
      const auto &a = std::get<CTensor>(env[op.getOperand(0)]);
      unsigned bw = bitWidthOf(a.elemTy);
      CTensor out{a.shape, a.elemTy, {}};
      for (const auto &e : a.elems) {
        if (e.poison) { out.elems.push_back({true, 0}); continue; }
        llvm::APInt ap(bw, e.bits);
        unsigned r = isa<math::CtPopOp>(op) ? ap.popcount()
                     : isa<math::CountLeadingZerosOp>(op) ? ap.countl_zero()
                     : ap.countr_zero();
        out.elems.push_back({false, maskU(r, bw)});
      }
      setR(0, std::move(out));
      return true;
    }
    if (isa<math::SqrtOp, triton::PreciseSqrtOp, math::ExpOp, math::Exp2Op, math::LogOp,
            math::Log2Op, math::SinOp, math::CosOp, math::RsqrtOp, math::ErfOp, math::TanhOp>(op)) {
      const auto &a = std::get<CTensor>(env[op.getOperand(0)]);
      Type dstEt = getElemTy(op.getResult(0).getType());
      arith::FastMathFlags fmf = arith::FastMathFlags::none;
      if (auto so = dyn_cast<math::SqrtOp>(op))
        fmf = so.getFastmath();
      bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
      CTensor out{a.shape, dstEt, {}};
      for (const auto &e : a.elems) {
        if (e.poison) { out.elems.push_back({true, 0}); continue; }
        llvm::APFloat orig = toAPF(e.bits, a.elemTy);
        llvm::APFloat fr(0.0);
        if (isa<math::SqrtOp, triton::PreciseSqrtOp>(op) && isa<Float32Type>(dstEt) && isa<Float32Type>(a.elemTy)) {
          // Single-rounded float sqrt avoids double-rounding on f32 midpoints.
          fr = llvm::APFloat(std::sqrt(orig.convertToFloat()));
        } else {
          llvm::APFloat fa = orig;
          bool loses = false;
          fa.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven, &loses);
          double d = fa.convertToDouble();
          double r = isa<math::SqrtOp, triton::PreciseSqrtOp>(op) ? std::sqrt(d)
                     : isa<math::ExpOp>(op) ? std::exp(d)
                     : isa<math::Exp2Op>(op) ? std::exp2(d)
                     : isa<math::LogOp>(op) ? std::log(d)
                     : isa<math::Log2Op>(op) ? std::log2(d)
                     : isa<math::SinOp>(op) ? std::sin(d)
                     : isa<math::CosOp>(op) ? std::cos(d)
                     : isa<math::RsqrtOp>(op) ? (1.0 / std::sqrt(d))
                     : isa<math::ErfOp>(op) ? std::erf(d)
                     : std::tanh(d);
          fr = llvm::APFloat(r);
          fr.convert(fpSem(dstEt), llvm::APFloat::rmNearestTiesToEven, &loses);
        }
        if (fmfViol(fmf, orig) || fmfViol(fmf, fr))
          out.elems.push_back({true, 0});
        else
          out.elems.push_back({false, fromAPF(fr), hasNsz && fr.isZero()});
      }
      setR(0, std::move(out));
      return true;
    }

    if (auto o = dyn_cast<triton::ClampFOp>(op)) {
      const auto &xt = std::get<CTensor>(env[o.getX()]);
      const auto &lot = std::get<CTensor>(env[o.getMin()]);
      const auto &hit = std::get<CTensor>(env[o.getMax()]);
      bool propNan = (o.getPropagateNan() == triton::PropagateNan::ALL);
      CTensor out{xt.shape, xt.elemTy, {}};
      for (size_t i = 0; i < xt.elems.size(); ++i) {
        if (xt.elems[i].poison || lot.elems[i].poison || hit.elems[i].poison) {
          out.elems.push_back({true, 0}); continue;
        }
        llvm::APFloat x = toAPF(xt.elems[i].bits, xt.elemTy);
        llvm::APFloat lo = toAPF(lot.elems[i].bits, xt.elemTy);
        llvm::APFloat hi = toAPF(hit.elems[i].bits, xt.elemTy);
        llvm::APFloat res = propNan ? llvm::minimum(llvm::maximum(x, lo), hi)
                                    : llvm::minnum(llvm::maxnum(x, lo), hi);
        out.elems.push_back({false, fromAPF(res)});
      }
      setR(0, std::move(out));
      return true;
    }

    if (auto o = dyn_cast<triton::AddPtrOp>(op)) {
      const auto &pt = std::get<CTensor>(env[o.getPtr()]);
      const auto &ot = std::get<CTensor>(env[o.getOffset()]);
      unsigned eb = byteWidthOf(cast<triton::PointerType>(pt.elemTy).getPointeeType());
      unsigned obw = bitWidthOf(ot.elemTy);
      CTensor out{pt.shape, pt.elemTy, {}};
      for (size_t i = 0; i < pt.elems.size(); ++i) {
        if (pt.elems[i].poison || ot.elems[i].poison) { out.elems.push_back({true, 0}); continue; }
        uint64_t addr = pt.elems[i].bits + static_cast<uint64_t>(toS(ot.elems[i].bits, obw)) * eb;
        out.elems.push_back({false, addr});
      }
      setR(0, std::move(out));
      return true;
    }

    if (auto o = dyn_cast<triton::MakeRangeOp>(op)) {
      Type rty = o.getType(), ety = getElemTy(rty);
      unsigned bw = bitWidthOf(ety);
      CTensor out{getShape(rty), ety, {}};
      for (int64_t k = static_cast<int32_t>(o.getStart()); k < static_cast<int32_t>(o.getEnd()); ++k)
        out.elems.push_back({false, maskU(static_cast<uint64_t>(k), bw)});
      setR(0, std::move(out));
      return true;
    }
    if (auto o = dyn_cast<triton::SplatOp>(op)) {
      const auto &a = std::get<CTensor>(env[o.getSrc()]);
      auto sh = getShape(o.getType());
      setR(0, CTensor{sh, a.elemTy, std::vector<CElem>(numelOf(sh), a.elems[0])});
      return true;
    }
    if (auto o = dyn_cast<triton::UnsplatOp>(op)) {
      const auto &a = std::get<CTensor>(env[o.getSrc()]);
      setR(0, CTensor{{}, a.elemTy, {a.elems[0]}});
      return true;
    }
    if (auto o = dyn_cast<triton::ExpandDimsOp>(op)) {
      const auto &a = std::get<CTensor>(env[o.getSrc()]);
      setR(0, CTensor{getShape(o.getType()), a.elemTy, a.elems});
      return true;
    }
    if (auto o = dyn_cast<triton::BroadcastOp>(op)) {
      const auto &a = std::get<CTensor>(env[o.getSrc()]);
      auto dsh = getShape(o.getType());
      CTensor out{dsh, a.elemTy, {}};
      llvm::SmallVector<int64_t, 4> dc, sc(a.shape.size());
      for (size_t df = 0; df < numelOf(dsh); ++df) {
        coordsFromFlat(df, dsh, dc);
        for (size_t d = 0; d < a.shape.size(); ++d) sc[d] = (a.shape[d] == 1) ? 0 : dc[d];
        out.elems.push_back(a.elems[flatFromCoords(sc, a.shape)]);
      }
      setR(0, std::move(out));
      return true;
    }
    if (auto o = dyn_cast<triton::ReshapeOp>(op)) {
      const auto &a = std::get<CTensor>(env[o.getSrc()]);
      setR(0, CTensor{getShape(o.getType()), a.elemTy, a.elems});
      return true;
    }
    if (auto o = dyn_cast<triton::TransOp>(op)) {
      const auto &a = std::get<CTensor>(env[o.getSrc()]);
      auto ord = o.getOrder();
      auto dsh = getShape(o.getType());
      CTensor out{dsh, a.elemTy, {}};
      llvm::SmallVector<int64_t, 4> dc, sc(ord.size());
      for (size_t df = 0; df < numelOf(dsh); ++df) {
        coordsFromFlat(df, dsh, dc);
        for (size_t od = 0; od < ord.size(); ++od) sc[ord[od]] = dc[od];
        out.elems.push_back(a.elems[flatFromCoords(sc, a.shape)]);
      }
      setR(0, std::move(out));
      return true;
    }
    if (auto o = dyn_cast<triton::JoinOp>(op)) {
      const auto &a = std::get<CTensor>(env[o.getLhs()]);
      const auto &b = std::get<CTensor>(env[o.getRhs()]);
      CTensor out{getShape(o.getType()), a.elemTy, {}};
      for (size_t i = 0; i < a.elems.size(); ++i) { out.elems.push_back(a.elems[i]); out.elems.push_back(b.elems[i]); }
      setR(0, std::move(out));
      return true;
    }
    if (auto o = dyn_cast<triton::SplitOp>(op)) {
      const auto &a = std::get<CTensor>(env[o.getSrc()]);
      CTensor r0{getShape(o.getOutLHS().getType()), a.elemTy, {}};
      CTensor r1{getShape(o.getOutRHS().getType()), a.elemTy, {}};
      for (size_t i = 0; i < a.elems.size() / 2; ++i) { r0.elems.push_back(a.elems[2 * i]); r1.elems.push_back(a.elems[2 * i + 1]); }
      setR(0, std::move(r0)); setR(1, std::move(r1));
      return true;
    }

    if (auto o = dyn_cast<triton::DotOp>(op)) {
      const auto &a = std::get<CTensor>(env[o.getA()]);
      const auto &b = std::get<CTensor>(env[o.getB()]);
      const auto &c = std::get<CTensor>(env[o.getC()]);
      int64_t B = (a.shape.size() == 3) ? a.shape[0] : 1;
      int64_t M = a.shape[a.shape.size() - 2], K = a.shape[a.shape.size() - 1], N = b.shape[b.shape.size() - 1];
      bool isFP = isa<FloatType>(c.elemTy);
      unsigned cbw = bitWidthOf(c.elemTy), abw = bitWidthOf(a.elemTy), bbw = bitWidthOf(b.elemTy);
      CTensor out{getShape(o.getType()), c.elemTy, {}};
      for (int64_t bi = 0; bi < B; ++bi)
        for (int64_t m = 0; m < M; ++m)
          for (int64_t n = 0; n < N; ++n) {
            CElem acc = c.elems[bi * M * N + m * N + n];
            for (int64_t k = 0; k < K; ++k) {
              CElem ea = a.elems[bi * M * K + m * K + k];
              CElem eb = b.elems[bi * K * N + k * N + n];
              if (acc.poison || ea.poison || eb.poison) { acc = {true, 0}; continue; }
              if (isFP) {
                llvm::APFloat fa = toAPF(ea.bits, a.elemTy), fb = toAPF(eb.bits, b.elemTy), fc = toAPF(acc.bits, c.elemTy);
                bool l = false;
                if (a.elemTy != c.elemTy) fa.convert(fpSem(c.elemTy), llvm::APFloat::rmNearestTiesToEven, &l);
                if (b.elemTy != c.elemTy) fb.convert(fpSem(c.elemTy), llvm::APFloat::rmNearestTiesToEven, &l);
                fa.multiply(fb, llvm::APFloat::rmNearestTiesToEven);
                fc.add(fa, llvm::APFloat::rmNearestTiesToEven);
                acc = {false, fromAPF(fc)};
              } else {
                acc = {false, maskU(acc.bits + static_cast<uint64_t>(toS(ea.bits, abw) * toS(eb.bits, bbw)), cbw)};
              }
            }
            out.elems.push_back(acc);
          }
      setR(0, std::move(out));
      return true;
    }

    if (auto o = dyn_cast<triton::ReduceOp>(op)) {
      int32_t ax = o.getAxis();
      size_t nIn = o.getSrcs().size();
      std::vector<const CTensor *> srcs;
      for (Value v : o.getSrcs()) srcs.push_back(&std::get<CTensor>(env[v]));
      auto ssh = srcs[0]->shape;
      int64_t axLen = ssh[ax];
      llvm::SmallVector<int64_t, 4> osh;
      for (size_t d = 0; d < ssh.size(); ++d) if (static_cast<int32_t>(d) != ax) osh.push_back(ssh[d]);
      Block &comb = o.getCombineOp().front();
      std::vector<std::vector<CElem>> outL(nIn);
      llvm::SmallVector<int64_t, 4> oc, sc;
      for (size_t of = 0; of < numelOf(osh); ++of) {
        coordsFromFlat(of, osh, oc);
        sc = oc; sc.insert(sc.begin() + ax, 0);
        size_t f0 = flatFromCoords(sc, ssh);
        std::vector<CVal> accs;
        for (size_t r = 0; r < nIn; ++r) accs.push_back(CTensor{{}, srcs[r]->elemTy, {srcs[r]->elems[f0]}});
        for (int64_t k = 1; k < axLen; ++k) {
          sc[ax] = k;
          size_t fk = flatFromCoords(sc, ssh);
          auto sub = env;
          for (size_t r = 0; r < nIn; ++r) {
            sub[comb.getArgument(r)] = accs[r];
            sub[comb.getArgument(nIn + r)] = CTensor{{}, srcs[r]->elemTy, {srcs[r]->elems[fk]}};
          }
          std::vector<CVal> nxt;
          if (!execBlock(comb, sub, nxt, nullptr)) return false;
          if (st_.ub || st_.boundHit) return true;
          accs = std::move(nxt);
        }
        for (size_t r = 0; r < nIn; ++r) outL[r].push_back(std::get<CTensor>(accs[r]).elems[0]);
      }
      for (size_t r = 0; r < nIn; ++r) {
        Type rty = op.getResult(r).getType();
        setR(r, CTensor{getShape(rty), getElemTy(rty), std::move(outL[r])});
      }
      return true;
    }

    if (op.getName().getStringRef() == "tt.cat") {
      const auto &a = std::get<CTensor>(env[op.getOperand(0)]);
      const auto &b = std::get<CTensor>(env[op.getOperand(1)]);
      CTensor out{getShape(op.getResult(0).getType()), a.elemTy, a.elems};
      out.elems.insert(out.elems.end(), b.elems.begin(), b.elems.end());
      setR(0, std::move(out));
      return true;
    }

    if (auto o = dyn_cast<triton::GatherOp>(op)) {
      const auto &src = std::get<CTensor>(env[o.getSrc()]);
      const auto &idx = std::get<CTensor>(env[o.getIndices()]);
      int32_t ax = o.getAxis();
      auto dsh = getShape(o.getType());
      int64_t axLen = src.shape[ax];
      unsigned ibw = bitWidthOf(idx.elemTy);
      CTensor out{dsh, src.elemTy, {}};
      llvm::SmallVector<int64_t, 4> dc;
      for (size_t df = 0; df < numelOf(dsh); ++df) {
        coordsFromFlat(df, dsh, dc);
        if (idx.elems[df].poison) { out.elems.push_back({true, 0}); continue; }
        int64_t k = toS(idx.elems[df].bits, ibw);
        if (k < 0 || k >= axLen) { out.elems.push_back({true, 0}); continue; }
        dc[ax] = k;
        out.elems.push_back(src.elems[flatFromCoords(dc, src.shape)]);
      }
      setR(0, std::move(out));
      return true;
    }

    if (auto o = dyn_cast<triton::HistogramOp>(op)) {
      const auto &src = std::get<CTensor>(env[o.getSrc()]);
      const CTensor *mask = o.getMask() ? &std::get<CTensor>(env[o.getMask()]) : nullptr;
      auto dsh = getShape(o.getType());
      Type ety = getElemTy(o.getType());
      unsigned bw = bitWidthOf(ety), sbw = bitWidthOf(src.elemTy);
      int64_t nbins = dsh[0];
      std::vector<uint64_t> counts(static_cast<size_t>(nbins), 0);
      bool anyPoison = false;
      for (size_t i = 0; i < src.elems.size(); ++i) {
        if (mask && mask->elems[i].poison) { anyPoison = true; continue; }
        if (mask && (mask->elems[i].bits & 1) == 0) continue;
        if (src.elems[i].poison) { anyPoison = true; continue; }
        uint64_t v = maskU(src.elems[i].bits, sbw);
        if (v < static_cast<uint64_t>(nbins)) counts[v] = maskU(counts[v] + 1, bw);
      }
      CTensor out{dsh, ety, {}};
      for (int64_t b = 0; b < nbins; ++b)
        out.elems.push_back({anyPoison, counts[static_cast<size_t>(b)]});
      setR(0, std::move(out));
      return true;
    }

    if (auto o = dyn_cast<triton::ScanOp>(op)) {
      int32_t ax = o.getAxis();
      bool rev = o.getReverse();
      size_t nIn = o.getSrcs().size();
      std::vector<const CTensor *> srcs;
      for (Value v : o.getSrcs()) srcs.push_back(&std::get<CTensor>(env[v]));
      auto ssh = srcs[0]->shape;
      int64_t axLen = ssh[ax];
      llvm::SmallVector<int64_t, 4> osh;
      for (size_t d = 0; d < ssh.size(); ++d) if (static_cast<int32_t>(d) != ax) osh.push_back(ssh[d]);
      Block &comb = o.getCombineOp().front();
      std::vector<std::vector<CElem>> outL(nIn, std::vector<CElem>(srcs[0]->elems.size()));
      llvm::SmallVector<int64_t, 4> oc, sc;
      for (size_t of = 0; of < numelOf(osh); ++of) {
        coordsFromFlat(of, osh, oc);
        sc = oc; sc.insert(sc.begin() + ax, 0);
        std::vector<CVal> accs;
        for (int64_t step = 0; step < axLen; ++step) {
          int64_t k = rev ? (axLen - 1 - step) : step;
          sc[ax] = k;
          size_t fk = flatFromCoords(sc, ssh);
          std::vector<CVal> cur;
          for (size_t r = 0; r < nIn; ++r) cur.push_back(CTensor{{}, srcs[r]->elemTy, {srcs[r]->elems[fk]}});
          if (step == 0) {
            accs = std::move(cur);
          } else {
            auto sub = env;
            for (size_t r = 0; r < nIn; ++r) {
              sub[comb.getArgument(r)] = accs[r];
              sub[comb.getArgument(nIn + r)] = cur[r];
            }
            std::vector<CVal> nxt;
            if (!execBlock(comb, sub, nxt, nullptr)) return false;
            if (st_.ub || st_.boundHit) return true;
            accs = std::move(nxt);
          }
          for (size_t r = 0; r < nIn; ++r) outL[r][fk] = std::get<CTensor>(accs[r]).elems[0];
        }
      }
      for (size_t r = 0; r < nIn; ++r) {
        Type rty = op.getResult(r).getType();
        setR(r, CTensor{getShape(rty), getElemTy(rty), std::move(outL[r])});
      }
      return true;
    }

    if (auto o = dyn_cast<triton::LoadOp>(op)) {
      const auto &pt = std::get<CTensor>(env[o.getPtr()]);
      const CTensor *mt = o.getMask() ? &std::get<CTensor>(env[o.getMask()]) : nullptr;
      const CTensor *ot = o.getOther() ? &std::get<CTensor>(env[o.getOther()]) : nullptr;
      Type rty = o.getType(), ety = getElemTy(rty);
      unsigned nb = byteWidthOf(ety);
      CTensor out{getShape(rty), ety, {}};
      for (size_t i = 0; i < pt.elems.size(); ++i) {
        bool m = true;
        if (mt) {
          if (mt->elems[i].poison) { st_.setUB("load poison mask"); return true; }
          m = (mt->elems[i].bits & 1) != 0;
        }
        if (m) {
          if (pt.elems[i].poison) { st_.setUB("load poison ptr"); return true; }
          out.elems.push_back(o.getIsVolatile()
                                  ? st_.loadVolatileBytes(pt.elems[i].bits, nb, ety)
                                  : st_.loadBytes(pt.elems[i].bits, nb, ety));
        } else {
          out.elems.push_back(ot ? ot->elems[i] : CElem{true, 0});
        }
      }
      setR(0, std::move(out));
      return true;
    }

    if (auto o = dyn_cast<triton::StoreOp>(op)) {
      const auto &pt = std::get<CTensor>(env[o.getPtr()]);
      const auto &vt = std::get<CTensor>(env[o.getValue()]);
      const CTensor *mt = o.getMask() ? &std::get<CTensor>(env[o.getMask()]) : nullptr;
      for (size_t i = 0; i < pt.elems.size(); ++i) {
        bool m = true;
        if (mt) {
          if (mt->elems[i].poison) { st_.setUB("store poison mask"); return true; }
          m = (mt->elems[i].bits & 1) != 0;
        }
        if (m) {
          if (pt.elems[i].poison) { st_.setUB("store poison ptr"); return true; }
          st_.storeBytes(pt.elems[i].bits, vt.elems[i], vt.elemTy);
        }
      }
      return true;
    }

    if (auto o = dyn_cast<triton::AtomicStoreOp>(op)) {
      const auto &pt = std::get<CTensor>(env[o.getPtr()]);
      const auto &vt = std::get<CTensor>(env[o.getValue()]);
      const CTensor *mt = o.getMask() ? &std::get<CTensor>(env[o.getMask()]) : nullptr;
      for (size_t i = 0; i < pt.elems.size(); ++i) {
        bool m = true;
        if (mt) {
          if (mt->elems[i].poison) { st_.setUB("atomic_store poison mask"); return true; }
          m = (mt->elems[i].bits & 1) != 0;
        }
        if (m) {
          if (pt.elems[i].poison) { st_.setUB("atomic_store poison ptr"); return true; }
          st_.storeBytes(pt.elems[i].bits, vt.elems[i], vt.elemTy);
        }
      }
      return true;
    }

    if (auto o = dyn_cast<triton::AtomicRMWOp>(op)) {
      const auto &pt = std::get<CTensor>(env[o.getPtr()]);
      const auto &vt = std::get<CTensor>(env[o.getVal()]);
      const CTensor *mt = o.getMask() ? &std::get<CTensor>(env[o.getMask()]) : nullptr;
      unsigned nb = byteWidthOf(vt.elemTy), bw = bitWidthOf(vt.elemTy);
      CTensor out{vt.shape, vt.elemTy, {}};
      for (size_t i = 0; i < pt.elems.size(); ++i) {
        bool m = true;
        if (mt) {
          if (mt->elems[i].poison) { st_.setUB("atomic_rmw poison mask"); return true; }
          m = (mt->elems[i].bits & 1) != 0;
        }
        if (m) {
          if (pt.elems[i].poison) { st_.setUB("atomic_rmw poison ptr"); return true; }
          CElem old = st_.loadBytes(pt.elems[i].bits, nb, vt.elemTy);
          CElem ev = vt.elems[i];
          CElem nv{(o.getAtomicRmwOp() == triton::RMWOp::XCHG) ? ev.poison : (old.poison || ev.poison), 0};
          if (!nv.poison) {
            switch (o.getAtomicRmwOp()) {
            case triton::RMWOp::ADD: nv.bits = maskU(old.bits + ev.bits, bw); break;
            case triton::RMWOp::FADD: { auto f = toAPF(old.bits, vt.elemTy); f.add(toAPF(ev.bits, vt.elemTy), llvm::APFloat::rmNearestTiesToEven); nv.bits = fromAPF(f); break; }
            case triton::RMWOp::AND: nv.bits = old.bits & ev.bits; break;
            case triton::RMWOp::OR:  nv.bits = old.bits | ev.bits; break;
            case triton::RMWOp::XOR: nv.bits = old.bits ^ ev.bits; break;
            case triton::RMWOp::XCHG: nv.bits = ev.bits; break;
            case triton::RMWOp::MAX: nv.bits = toS(old.bits, bw) > toS(ev.bits, bw) ? old.bits : ev.bits; break;
            case triton::RMWOp::MIN: nv.bits = toS(old.bits, bw) < toS(ev.bits, bw) ? old.bits : ev.bits; break;
            case triton::RMWOp::UMAX: nv.bits = old.bits > ev.bits ? old.bits : ev.bits; break;
            case triton::RMWOp::UMIN: nv.bits = old.bits < ev.bits ? old.bits : ev.bits; break;
            }
          }
          st_.storeBytes(pt.elems[i].bits, nv, vt.elemTy);
          out.elems.push_back(old);
        } else {
          out.elems.push_back({true, 0});
        }
      }
      setR(0, std::move(out));
      return true;
    }

    if (auto o = dyn_cast<triton::AtomicLoadOp>(op)) {
      const auto &pt = std::get<CTensor>(env[o.getPtr()]);
      const CTensor *mt = o.getMask() ? &std::get<CTensor>(env[o.getMask()]) : nullptr;
      Type rty = o.getType(), ety = getElemTy(rty);
      unsigned nb = byteWidthOf(ety);
      CTensor out{getShape(rty), ety, {}};
      for (size_t i = 0; i < pt.elems.size(); ++i) {
        bool m = true;
        if (mt) {
          if (mt->elems[i].poison) { st_.setUB("atomic_load poison mask"); return true; }
          m = (mt->elems[i].bits & 1) != 0;
        }
        if (m) {
          if (pt.elems[i].poison) { st_.setUB("atomic_load poison ptr"); return true; }
          out.elems.push_back(st_.loadBytes(pt.elems[i].bits, nb, ety));
        } else {
          out.elems.push_back({true, 0});
        }
      }
      setR(0, std::move(out));
      return true;
    }

    if (auto o = dyn_cast<triton::AtomicCASOp>(op)) {
      const auto &pt = std::get<CTensor>(env[o.getPtr()]);
      const auto &ct = std::get<CTensor>(env[o.getCmp()]);
      const auto &vt = std::get<CTensor>(env[o.getVal()]);
      unsigned nb = byteWidthOf(vt.elemTy), bw = bitWidthOf(vt.elemTy);
      CTensor out{vt.shape, vt.elemTy, {}};
      for (size_t i = 0; i < pt.elems.size(); ++i) {
        if (pt.elems[i].poison || ct.elems[i].poison) {
          st_.setUB("atomic_cas poison ptr/cmp");
          return true;
        }
        CElem old = st_.loadBytes(pt.elems[i].bits, nb, vt.elemTy);
        if (old.poison) {
          st_.setUB("atomic_cas poison mem");
          return true;
        }
        if (maskU(old.bits, bw) == maskU(ct.elems[i].bits, bw))
          st_.storeBytes(pt.elems[i].bits, vt.elems[i], vt.elemTy);
        out.elems.push_back(old);
      }
      setR(0, std::move(out));
      return true;
    }

    if (auto o = dyn_cast<LLVM::AssumeOp>(op)) {
      CElem c = std::get<CTensor>(env[o.getCond()]).elems[0];
      if (c.poison || (c.bits & 1) == 0) st_.setUB("llvm.intr.assume false");
      return true;
    }
    if (auto o = dyn_cast<triton::AssertOp>(op)) {
      for (const auto &e : std::get<CTensor>(env[o.getCondition()]).elems)
        if (e.poison || (e.bits & 1) == 0) st_.setUB("tt.assert false");
      return true;
    }

    if (auto o = dyn_cast<triton::amdgpu::MakeBufferDescOp>(op)) {
      auto ptrTy = cast<triton::PointerType>(o.getBase().getType());
      setR(0, CBufferDesc{std::get<CTensor>(env[o.getBase()]).elems[0],
                          std::get<CTensor>(env[o.getNumRecords()]).elems[0],
                          ptrTy.getPointeeType()});
      return true;
    }
    if (auto o = dyn_cast<triton::amdgpu::BufferLoadOp>(op)) {
      CElem base{false, 0}, nrec{false, static_cast<uint64_t>(triton::amdgpu::kDefaultBufferSizeBytes)};
      if (std::holds_alternative<CBufferDesc>(env[o.getPtr()])) {
        base = std::get<CBufferDesc>(env[o.getPtr()]).base;
        nrec = std::get<CBufferDesc>(env[o.getPtr()]).numRecords;
      } else {
        base = std::get<CTensor>(env[o.getPtr()]).elems[0];
      }
      const auto &ot = std::get<CTensor>(env[o.getOffsets()]);
      const CTensor *mt = o.getMask() ? &std::get<CTensor>(env[o.getMask()]) : nullptr;
      const CTensor *otherT = o.getOther() ? &std::get<CTensor>(env[o.getOther()]) : nullptr;
      const CTensor *stT = o.getSoffset() ? &std::get<CTensor>(env[o.getSoffset()]) : nullptr;
      Type rty = o.getType(), ety = getElemTy(rty);
      unsigned nb = byteWidthOf(ety);
      CTensor out{getShape(rty), ety, {}};
      for (size_t i = 0; i < ot.elems.size(); ++i) {
        bool m = true;
        if (mt) {
          if (mt->elems[i].poison) { st_.setUB("buffer_load poison mask"); return true; }
          m = (mt->elems[i].bits & 1) != 0;
        }
        if (!m) {
          out.elems.push_back(otherT ? otherT->elems[i] : CElem{false, 0});
          continue;
        }
        CElem es = stT ? ((stT->elems.size() == 1) ? stT->elems[0] : stT->elems[i]) : CElem{false, 0};
        if (base.poison || nrec.poison || ot.elems[i].poison || es.poison) {
          st_.setUB("buffer_load poison operand"); return true;
        }
        uint32_t voff = static_cast<uint32_t>(ot.elems[i].bits) * nb;
        uint32_t soff = static_cast<uint32_t>(es.bits) * nb;
        uint64_t tot = static_cast<uint64_t>(voff) + static_cast<uint64_t>(soff);
        if (tot + nb <= static_cast<uint32_t>(nrec.bits))
          out.elems.push_back(st_.loadBytes(base.bits + tot, nb, ety));
        else
          out.elems.push_back({false, 0});
      }
      setR(0, std::move(out));
      return true;
    }
    if (auto o = dyn_cast<triton::amdgpu::BufferStoreOp>(op)) {
      CElem base{false, 0}, nrec{false, static_cast<uint64_t>(triton::amdgpu::kDefaultBufferSizeBytes)};
      if (std::holds_alternative<CBufferDesc>(env[o.getPtr()])) {
        base = std::get<CBufferDesc>(env[o.getPtr()]).base;
        nrec = std::get<CBufferDesc>(env[o.getPtr()]).numRecords;
      } else {
        base = std::get<CTensor>(env[o.getPtr()]).elems[0];
      }
      const auto &vt = std::get<CTensor>(env[o.getValue()]);
      const auto &ot = std::get<CTensor>(env[o.getOffsets()]);
      const CTensor *mt = o.getMask() ? &std::get<CTensor>(env[o.getMask()]) : nullptr;
      const CTensor *stT = o.getSoffset() ? &std::get<CTensor>(env[o.getSoffset()]) : nullptr;
      unsigned nb = byteWidthOf(vt.elemTy);
      for (size_t i = 0; i < ot.elems.size(); ++i) {
        bool m = true;
        if (mt) {
          if (mt->elems[i].poison) { st_.setUB("buffer_store poison mask"); return true; }
          m = (mt->elems[i].bits & 1) != 0;
        }
        if (!m) continue;
        CElem es = stT ? ((stT->elems.size() == 1) ? stT->elems[0] : stT->elems[i]) : CElem{false, 0};
        if (base.poison || nrec.poison || ot.elems[i].poison || es.poison) {
          st_.setUB("buffer_store poison operand"); return true;
        }
        uint32_t voff = static_cast<uint32_t>(ot.elems[i].bits) * nb;
        uint32_t soff = static_cast<uint32_t>(es.bits) * nb;
        uint64_t tot = static_cast<uint64_t>(voff) + static_cast<uint64_t>(soff);
        if (tot + nb <= static_cast<uint32_t>(nrec.bits))
          st_.storeBytes(base.bits + tot, vt.elems[i], vt.elemTy);
      }
      return true;
    }

    if (isa<triton::gpu::ConvertLayoutOp, UnrealizedConversionCastOp>(op) ||
        op.getName().getStringRef() == "gluon.convert_layout") {
      if (op.getNumOperands() == 1 && op.getNumResults() == 1) {
        setR(0, env[op.getOperand(0)]);
        return true;
      }
    }

    if (auto o = dyn_cast<triton::gpu::LocalAllocOp>(op)) {
      auto mdTy = cast<triton::gpu::MemDescType>(o.getType());
      auto sh = getShape(mdTy);
      Type ety = mdTy.getElementType();
      int bid = st_.nextBuf++;
      CSharedBuf sb{sh, ety, o.getSrc() ? std::get<CTensor>(env[o.getSrc()]).elems
                                        : std::vector<CElem>(numelOf(sh), {true, 0}), true};
      st_.smem[bid] = std::move(sb);
      setR(0, CMemDesc{bid, sh, sh, ety, {}, {}, {}});
      return true;
    }
    if (auto o = dyn_cast<triton::gpu::LocalDeallocOp>(op)) {
      const auto &md = std::get<CMemDesc>(env[o.getSrc()]);
      if (st_.hasPendingWrite(md.bufId) || !st_.smem[md.bufId].alive) {
        st_.setUB("local_dealloc race or double-free"); return true;
      }
      st_.smem[md.bufId].alive = false;
      return true;
    }
    if (isa<triton::gpu::BarrierOp, triton::nvidia_gpu::TMEMWaitOp>(op)) return true;

    if (auto o = dyn_cast<triton::gpu::LocalLoadOp>(op)) {
      const auto &md = std::get<CMemDesc>(env[o.getSrc()]);
      if (st_.hasPendingWrite(md.bufId) || !st_.smem[md.bufId].alive) {
        st_.setUB("local_load race or UAF"); return true;
      }
      const auto &buf = st_.smem[md.bufId];
      CTensor out{getShape(o.getType()), md.elemTy, {}};
      for (int64_t k : resolveMD(md)) out.elems.push_back(buf.elems[k]);
      setR(0, std::move(out));
      return true;
    }
    if (auto o = dyn_cast<triton::gpu::LocalStoreOp>(op)) {
      const auto &vt = std::get<CTensor>(env[o.getSrc()]);
      const auto &md = std::get<CMemDesc>(env[o.getDst()]);
      if (st_.hasPendingWrite(md.bufId) || !st_.smem[md.bufId].alive) {
        st_.setUB("local_store race or UAF"); return true;
      }
      auto &buf = st_.smem[md.bufId];
      auto idxs = resolveMD(md);
      for (size_t i = 0; i < idxs.size(); ++i) buf.elems[idxs[i]] = vt.elems[i];
      return true;
    }
    if (auto o = dyn_cast<triton::gpu::MemDescIndexOp>(op)) {
      const auto &md = std::get<CMemDesc>(env[o.getSrc()]);
      CElem ie = std::get<CTensor>(env[o.getIndex()]).elems[0];
      if (ie.poison) { st_.setUB("memdesc_index poison"); return true; }
      CMemDesc out = md;
      out.shape = getShape(o.getType());
      out.prefix.push_back(static_cast<int64_t>(ie.bits));
      setR(0, std::move(out));
      return true;
    }
    if (auto o = dyn_cast<triton::gpu::MemDescSubsliceOp>(op)) {
      CMemDesc out = std::get<CMemDesc>(env[o.getSrc()]);
      out.shape = getShape(o.getType());
      out.offsets.assign(o.getOffsets().begin(), o.getOffsets().end());
      setR(0, std::move(out));
      return true;
    }
    if (auto o = dyn_cast<triton::gpu::MemDescTransOp>(op)) {
      CMemDesc out = std::get<CMemDesc>(env[o.getSrc()]);
      out.shape = getShape(o.getType());
      out.perm.assign(o.getOrder().begin(), o.getOrder().end());
      setR(0, std::move(out));
      return true;
    }
    if (auto o = dyn_cast<triton::nvidia_gpu::TMEMAllocOp>(op)) {
      auto mdTy = cast<triton::gpu::MemDescType>(o.getType());
      auto sh = getShape(mdTy);
      Type ety = mdTy.getElementType();
      int bid = st_.nextBuf++;
      CSharedBuf sb{sh, ety, o.getSrc() ? std::get<CTensor>(env[o.getSrc()]).elems
                                        : std::vector<CElem>(numelOf(sh), {true, 0}), true};
      st_.smem[bid] = std::move(sb);
      env[o.getResult()] = CMemDesc{bid, sh, sh, ety, {}, {}, {}};
      if (o.getToken()) env[o.getToken()] = CToken{};
      return true;
    }
    if (auto o = dyn_cast<triton::nvidia_gpu::TMEMSubSliceOp>(op)) {
      CMemDesc out = std::get<CMemDesc>(env[o.getSrc()]);
      out.shape = getShape(o.getType());
      if (out.offsets.empty()) out.offsets.assign(out.shape.size(), 0);
      out.offsets[o.getDim()] += o.getOffset();
      setR(0, std::move(out));
      return true;
    }
    if (auto o = dyn_cast<triton::nvidia_gpu::TMEMLoadOp>(op)) {
      const auto &md = std::get<CMemDesc>(env[o.getSrc()]);
      if (!st_.smem[md.bufId].alive) { st_.setUB("tmem_load UAF"); return true; }
      const auto &buf = st_.smem[md.bufId];
      CTensor out{getShape(o.getResult().getType()), md.elemTy, {}};
      for (int64_t k : resolveMD(md)) out.elems.push_back(buf.elems[k]);
      if (o.getRed()) {
        int64_t M = out.shape[0], N = out.shape[1];
        bool isMin = (o.getRedOp() && *o.getRedOp() == triton::nvidia_gpu::TMEMLoadReduceModifier::MIN);
        bool doAbs = o.getAbs().value_or(false);
        bool propNaN = o.getNaN().value_or(false);
        CTensor redOut{getShape(o.getRed().getType()), md.elemTy, {}};
        for (int64_t m = 0; m < M; ++m) {
          auto prep = [&](CElem e) -> CElem {
            if (e.poison || !doAbs) return e;
            return {false, fromAPF(llvm::abs(toAPF(e.bits, md.elemTy)))};
          };
          CElem acc = prep(out.elems[static_cast<size_t>(m * N)]);
          for (int64_t n = 1; n < N; ++n) {
            CElem cur = prep(out.elems[static_cast<size_t>(m * N + n)]);
            if (acc.poison || cur.poison) { acc = {true, 0}; continue; }
            llvm::APFloat fa = toAPF(acc.bits, md.elemTy), fc = toAPF(cur.bits, md.elemTy);
            llvm::APFloat nr = propNaN ? (isMin ? llvm::minimum(fa, fc) : llvm::maximum(fa, fc))
                                       : (isMin ? llvm::minnum(fa, fc) : llvm::maxnum(fa, fc));
            acc = {false, fromAPF(nr)};
          }
          redOut.elems.push_back(acc);
        }
        env[o.getRed()] = std::move(redOut);
      }
      env[o.getResult()] = std::move(out);
      if (o.getToken()) env[o.getToken()] = CToken{};
      return true;
    }
    if (auto o = dyn_cast<triton::nvidia_gpu::TMEMStoreOp>(op)) {
      const auto &vt = std::get<CTensor>(env[o.getSrc()]);
      const auto &md = std::get<CMemDesc>(env[o.getDst()]);
      CElem pe = std::get<CTensor>(env[o.getPred()]).elems[0];
      if (pe.poison) { st_.setUB("tmem_store poison pred"); return true; }
      if (pe.bits & 1) {
        if (!st_.smem[md.bufId].alive) { st_.setUB("tmem_store UAF"); return true; }
        auto &buf = st_.smem[md.bufId];
        auto idxs = resolveMD(md);
        for (size_t i = 0; i < idxs.size(); ++i) buf.elems[idxs[i]] = vt.elems[i];
      }
      if (o.getToken()) env[o.getToken()] = CToken{};
      return true;
    }
    if (auto o = dyn_cast<triton::nvidia_gpu::TCGen5MMAOp>(op)) {
      const auto &mdA = std::get<CMemDesc>(env[o.getA()]);
      const auto &mdB = std::get<CMemDesc>(env[o.getB()]);
      const auto &mdD = std::get<CMemDesc>(env[o.getD()]);
      CElem pe = std::get<CTensor>(env[o.getPred()]).elems[0];
      CElem ue = std::get<CTensor>(env[o.getUseD()]).elems[0];
      if (pe.poison) { st_.setUB("tc_gen5_mma poison pred"); return true; }
      if (pe.bits & 1) {
        if (ue.poison) { st_.setUB("tc_gen5_mma poison useD"); return true; }
        if (!st_.smem[mdA.bufId].alive || !st_.smem[mdB.bufId].alive || !st_.smem[mdD.bufId].alive) {
          st_.setUB("tc_gen5_mma UAF"); return true;
        }
        auto &bufA = st_.smem[mdA.bufId], &bufB = st_.smem[mdB.bufId], &bufD = st_.smem[mdD.bufId];
        auto ixA = resolveMD(mdA), ixB = resolveMD(mdB), ixD = resolveMD(mdD);
        int64_t M = mdA.shape[0], K = mdA.shape[1], N = mdB.shape[1];
        bool isFP = isa<FloatType>(mdD.elemTy), isU = o.getIsUnsigned(), useD = (ue.bits & 1) != 0;
        unsigned dbw = bitWidthOf(mdD.elemTy), abw = bitWidthOf(mdA.elemTy), bbw = bitWidthOf(mdB.elemTy);
        for (int64_t m = 0; m < M; ++m)
          for (int64_t n = 0; n < N; ++n) {
            CElem prod{false, 0};
            if (isFP) {
              llvm::APFloat acc = llvm::APFloat::getZero(fpSem(mdD.elemTy));
              bool p = false;
              for (int64_t k = 0; k < K; ++k) {
                CElem ea = bufA.elems[ixA[m * K + k]], eb = bufB.elems[ixB[k * N + n]];
                if (ea.poison || eb.poison) { p = true; continue; }
                llvm::APFloat fa = toAPF(ea.bits, mdA.elemTy), fb = toAPF(eb.bits, mdB.elemTy);
                bool l = false;
                if (mdA.elemTy != mdD.elemTy) fa.convert(fpSem(mdD.elemTy), llvm::APFloat::rmNearestTiesToEven, &l);
                if (mdB.elemTy != mdD.elemTy) fb.convert(fpSem(mdD.elemTy), llvm::APFloat::rmNearestTiesToEven, &l);
                fa.multiply(fb, llvm::APFloat::rmNearestTiesToEven);
                if (k == 0) acc = fa; else acc.add(fa, llvm::APFloat::rmNearestTiesToEven);
              }
              prod = p ? CElem{true, 0} : CElem{false, fromAPF(acc)};
            } else {
              uint64_t acc = 0; bool p = false;
              for (int64_t k = 0; k < K; ++k) {
                CElem ea = bufA.elems[ixA[m * K + k]], eb = bufB.elems[ixB[k * N + n]];
                if (ea.poison || eb.poison) { p = true; continue; }
                uint64_t va = isU ? maskU(ea.bits, abw) : static_cast<uint64_t>(toS(ea.bits, abw));
                uint64_t vb = isU ? maskU(eb.bits, bbw) : static_cast<uint64_t>(toS(eb.bits, bbw));
                acc = maskU(acc + va * vb, dbw);
              }
              prod = p ? CElem{true, 0} : CElem{false, acc};
            }
            CElem ed = bufD.elems[ixD[m * N + n]];
            CElem res = prod;
            if (useD) {
              if (ed.poison || prod.poison) res = {true, 0};
              else if (isFP) {
                auto fd = toAPF(ed.bits, mdD.elemTy);
                fd.add(toAPF(prod.bits, mdD.elemTy), llvm::APFloat::rmNearestTiesToEven);
                res = {false, fromAPF(fd)};
              } else {
                res = {false, maskU(ed.bits + prod.bits, dbw)};
              }
            }
            bufD.elems[ixD[m * N + n]] = res;
          }
      }
      if (o.getToken()) env[o.getToken()] = CToken{};
      return true;
    }
    if (auto o = dyn_cast<triton::gpu::AsyncCopyGlobalToLocalOp>(op)) {
      const auto &pt = std::get<CTensor>(env[o.getSrc()]);
      const auto &md = std::get<CMemDesc>(env[o.getResult()]);
      if (!st_.smem[md.bufId].alive) { st_.setUB("async_copy UAF"); return true; }
      const CTensor *mt = o.getMask() ? &std::get<CTensor>(env[o.getMask()]) : nullptr;
      const CTensor *ot = o.getOther() ? &std::get<CTensor>(env[o.getOther()]) : nullptr;
      unsigned nb = byteWidthOf(md.elemTy);
      std::vector<CElem> vals;
      for (size_t i = 0; i < pt.elems.size(); ++i) {
        bool m = true;
        if (mt) {
          if (mt->elems[i].poison) { st_.setUB("async_copy poison mask"); return true; }
          m = (mt->elems[i].bits & 1) != 0;
        }
        if (m) {
          if (pt.elems[i].poison) { st_.setUB("async_copy poison ptr"); return true; }
          vals.push_back(st_.loadBytes(pt.elems[i].bits, nb, md.elemTy));
        } else {
          vals.push_back(ot ? ot->elems[i] : CElem{false, 0});
        }
      }
      st_.curAsync.push_back({md.bufId, resolveMD(md), std::move(vals)});
      setR(0, CToken{});
      return true;
    }
    if (isa<triton::gpu::AsyncCommitGroupOp>(op)) {
      st_.pendingAsync.push_back(std::move(st_.curAsync));
      st_.curAsync.clear();
      if (op.getNumResults() > 0) setR(0, CToken{});
      return true;
    }
    if (auto o = dyn_cast<triton::gpu::AsyncWaitOp>(op)) {
      int32_t num = o.getNum();
      while (static_cast<int32_t>(st_.pendingAsync.size()) > num) {
        auto grp = std::move(st_.pendingAsync.front());
        st_.pendingAsync.erase(st_.pendingAsync.begin());
        for (const auto &c : grp) {
          auto &buf = st_.smem[c.bufId];
          for (size_t i = 0; i < c.idxs.size(); ++i)
            if (c.idxs[i] >= 0 && static_cast<size_t>(c.idxs[i]) < buf.elems.size())
              buf.elems[c.idxs[i]] = c.vals[i];
        }
      }
      if (op.getNumResults() > 0) setR(0, CToken{});
      return true;
    }

    if (auto o = dyn_cast<scf::IfOp>(op)) {
      CElem c = std::get<CTensor>(env[o.getCondition()]).elems[0];
      if (c.poison) { st_.setUB("scf.if poison"); return true; }
      std::vector<CVal> res;
      if (c.bits & 1) {
        auto sub = env;
        if (!execBlock(o.getThenRegion().front(), sub, res, nullptr)) return false;
      } else if (!o.getElseRegion().empty()) {
        auto sub = env;
        if (!execBlock(o.getElseRegion().front(), sub, res, nullptr)) return false;
      }
      if (st_.ub || st_.boundHit) return true;
      for (unsigned i = 0; i < o.getNumResults(); ++i) setR(i, res[i]);
      return true;
    }
    if (auto o = dyn_cast<scf::ForOp>(op)) {
      const auto &lbT = std::get<CTensor>(env[o.getLowerBound()]);
      const auto &ubT = std::get<CTensor>(env[o.getUpperBound()]);
      const auto &stT = std::get<CTensor>(env[o.getStep()]);
      CElem lb = lbT.elems[0], ub = ubT.elems[0], st = stT.elems[0];
      if (lb.poison || ub.poison || st.poison) { st_.setUB("scf.for poison bound"); return true; }
      unsigned bw = bitWidthOf(lbT.elemTy);
      bool isU = o.getUnsignedCmp();
      std::vector<CVal> cur;
      for (Value v : o.getInitArgs()) cur.push_back(env[v]);
      uint64_t iv = maskU(lb.bits, bw);
      uint64_t ubU = maskU(ub.bits, bw), stU = maskU(st.bits, bw);
      unsigned iters = 0;
      Block &body = o.getRegion().front();
      while (isU ? (iv < ubU) : (toS(iv, bw) < toS(ubU, bw))) {
        if (++iters > st_.maxUnroll) { st_.boundHit = true; return true; }
        auto sub = env;
        sub[body.getArgument(0)] = CTensor{{}, lbT.elemTy, {{false, iv}}};
        for (size_t i = 0; i < cur.size(); ++i) sub[body.getArgument(i + 1)] = cur[i];
        std::vector<CVal> nxt;
        if (!execBlock(body, sub, nxt, nullptr)) return false;
        if (st_.ub || st_.boundHit) return true;
        cur = std::move(nxt);
        iv = maskU(iv + stU, bw);
      }
      for (unsigned i = 0; i < o.getNumResults(); ++i) setR(i, cur[i]);
      return true;
    }
    if (auto o = dyn_cast<scf::WhileOp>(op)) {
      std::vector<CVal> cur;
      for (Value v : o.getInits()) cur.push_back(env[v]);
      Block &bef = o.getBefore().front(), &aft = o.getAfter().front();
      unsigned iters = 0;
      while (true) {
        if (++iters > st_.maxUnroll) { st_.boundHit = true; return true; }
        auto bEnv = env;
        for (size_t i = 0; i < cur.size(); ++i) bEnv[bef.getArgument(i)] = cur[i];
        std::vector<CVal> condRes;
        if (!execBlock(bef, bEnv, condRes, nullptr)) return false;
        if (st_.ub || st_.boundHit) return true;
        CElem ce = std::get<CTensor>(condRes[0]).elems[0];
        if (ce.poison) { st_.setUB("scf.while poison cond"); return true; }
        std::vector<CVal> yld(condRes.begin() + 1, condRes.end());
        if ((ce.bits & 1) == 0) {
          for (unsigned i = 0; i < o.getNumResults(); ++i) setR(i, yld[i]);
          return true;
        }
        auto aEnv = env;
        for (size_t i = 0; i < yld.size(); ++i) aEnv[aft.getArgument(i)] = yld[i];
        std::vector<CVal> nxt;
        if (!execBlock(aft, aEnv, nxt, nullptr)) return false;
        if (st_.ub || st_.boundHit) return true;
        cur = std::move(nxt);
      }
    }

    if (auto o = dyn_cast<triton::GetProgramIdOp>(op)) {
      setR(0, CTensor{{}, o.getType(), {{false, st_.progId[static_cast<unsigned>(o.getAxis())]}}});
      return true;
    }
    if (auto o = dyn_cast<triton::GetNumProgramsOp>(op)) {
      setR(0, CTensor{{}, o.getType(), {{false, st_.numProgs[static_cast<unsigned>(o.getAxis())]}}});
      return true;
    }
    if (auto o = dyn_cast<triton::ExternElementwiseOp>(op)) {
      // Deterministic concrete hash of operands for uninterpreted pure extern calls
      const auto &a = std::get<CTensor>(env[o.getSrcs()[0]]);
      Type rty = o.getType(), dstEt = getElemTy(rty);
      unsigned dbw = bitWidthOf(dstEt);
      CTensor out{getShape(rty), dstEt, {}};
      for (size_t i = 0; i < a.elems.size(); ++i) {
        uint64_t h = 0x123456789ABCDEF0ULL;
        bool p = false;
        for (Value v : o.getSrcs()) {
          const auto &tv = std::get<CTensor>(env[v]);
          if (tv.elems[i].poison) p = true;
          h = (h * 1315423911ULL) ^ tv.elems[i].bits;
        }
        out.elems.push_back({p, maskU(h, dbw)});
      }
      setR(0, std::move(out));
      return true;
    }

    st_.err = "Unsupported op: " + op.getName().getStringRef().str();
    return false;
  }

  EvalState &st_;
};

static int comparePair(Operation *sf, Operation *tf,
                       const std::map<unsigned, std::string> &argMap) {
  auto sFI = cast<FunctionOpInterface>(sf);
  std::vector<CVal> args;
  for (unsigned i = 0; i < sFI.getNumArguments(); ++i) {
    Type ty = sFI.getArgumentTypes()[i];
    if (!isSupportedEvalType(ty)) {
      llvm::outs() << "EVAL_UNSUPPORTED: unsupported arg type\n";
      return 2;
    }
    if (argMap.count(i)) args.push_back(parseArgTensor(argMap.at(i), ty));
    else {
      auto sh = getShape(ty);
      args.push_back(CTensor{sh, getElemTy(ty), std::vector<CElem>(numelOf(sh), {false, 0})});
    }
  }

  EvalState sSt, tSt;
  sSt.maxUnroll = SrcUnrollArg ? SrcUnrollArg : UnrollArg;
  tSt.maxUnroll = TgtUnrollArg ? TgtUnrollArg : UnrollArg;
  std::vector<CVal> sRets, tRets;
  if (!ConcreteExec(sSt).execFunc(sf, args, sRets)) {
    llvm::outs() << "EVAL_UNSUPPORTED: src: " << sSt.err << "\n";
    return 2;
  }
  if (!ConcreteExec(tSt).execFunc(tf, args, tRets)) {
    llvm::outs() << "EVAL_UNSUPPORTED: tgt: " << tSt.err << "\n";
    return 2;
  }
  if (sSt.boundHit || tSt.boundHit) {
    llvm::outs() << "EVAL_BOUND_HIT\n";
    return 2;
  }
  if (sSt.ub) {
    llvm::outs() << "DISAGREE_SRC_UB: " << sSt.ubReason << "\n";
    return 3;
  }
  if (tSt.ub) {
    llvm::outs() << "CONFIRMED_UB: " << tSt.ubReason << "\n";
    return 1;
  }

  for (size_t i = 0; i < sRets.size() && i < tRets.size(); ++i) {
    if (std::holds_alternative<CTensor>(sRets[i]) && std::holds_alternative<CTensor>(tRets[i])) {
      const auto &sr = std::get<CTensor>(sRets[i]);
      const auto &tr = std::get<CTensor>(tRets[i]);
      for (size_t k = 0; k < sr.elems.size(); ++k) {
        if (!elemRefines(sr.elems[k], tr.elems[k], sr.elemTy)) {
          llvm::outs() << "CONFIRMED_VAL: ret[" << i << "][" << k << "]: src="
                       << fmtElem(sr.elems[k], sr.elemTy) << " != tgt="
                       << fmtElem(tr.elems[k], tr.elemTy) << "\n";
          return 1;
        }
      }
    }
  }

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
      llvm::outs() << "CONFIRMED_MEM: addr=0x" << llvm::format_hex_no_prefix(a, 1)
                   << " src=0x" << llvm::format_hex_no_prefix(sb, 2)
                   << " != tgt=" << (tp ? std::string("poison") : ("0x" + llvm::utohexstr(tb))) << "\n";
      return 1;
    }
  }

  for (uint64_t a : tSt.readAddrs) {
    if (!sSt.readAddrs.count(a)) {
      llvm::outs() << "CONFIRMED_OOB_READ_UB: tgt read addr 0x"
                   << llvm::format_hex_no_prefix(a, 1) << " never read by src\n";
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
  if (sSt.volEvents != tSt.volEvents) {
    llvm::outs() << "CONFIRMED_VOLATILE: src events=" << sSt.volEvents.size()
                 << " != tgt events=" << tSt.volEvents.size() << "\n";
    return 1;
  }
  return 0;
}

static int evalSingleFunc(Operation *fn, const std::string &name,
                          const std::map<unsigned, std::string> &argMap) {
  auto fi = cast<FunctionOpInterface>(fn);
  std::vector<CVal> args;
  for (unsigned i = 0; i < fi.getNumArguments(); ++i) {
    Type ty = fi.getArgumentTypes()[i];
    if (!isSupportedEvalType(ty)) {
      llvm::outs() << "EVAL_UNSUPPORTED: unsupported arg type\n";
      return 2;
    }
    if (argMap.count(i)) {
      args.push_back(parseArgTensor(argMap.at(i), ty));
    } else {
      auto sh = getShape(ty);
      args.push_back(CTensor{sh, getElemTy(ty), std::vector<CElem>(numelOf(sh), {false, 0})});
    }
  }

  EvalState st;
  st.maxUnroll = UnrollArg;
  std::vector<CVal> rets;
  if (!ConcreteExec(st).execFunc(fn, args, rets)) {
    llvm::outs() << "EVAL_UNSUPPORTED: " << st.err << "\n";
    return 2;
  }
  if (st.boundHit) {
    llvm::outs() << "EVAL_BOUND_HIT\n";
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
    if (std::holds_alternative<CTensor>(rets[i])) {
      const auto &tv = std::get<CTensor>(rets[i]);
      for (const auto &e : tv.elems)
        if (e.poison) anyPoison = true;
      llvm::outs() << "  ret_" << i << " = ";
      if (tv.elems.size() == 1) {
        llvm::outs() << fmtElem(tv.elems[0], tv.elemTy) << "\n";
      } else {
        llvm::outs() << "[";
        size_t lim = std::min<size_t>(tv.elems.size(), 8);
        for (size_t k = 0; k < lim; ++k) {
          if (k) llvm::outs() << ", ";
          llvm::outs() << fmtElem(tv.elems[k], tv.elemTy);
        }
        if (tv.elems.size() > lim) llvm::outs() << ", ...";
        llvm::outs() << "]\n";
      }
    }
  }
  llvm::outs() << "Return poison: " << (anyPoison ? "yes" : "no") << "\n";
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM y(argc, argv);
  DialectRegistry reg;
  registerTritonDialects(reg);
  llvm::cl::HideUnrelatedOptions(VeritonEvalCategory);
  llvm::cl::ParseCommandLineOptions(argc, argv, "Veriton-Eval: Zero-Z3 Concrete MLIR Evaluator for Triton\n");

  MLIRContext ctx(reg);
  ctx.loadAllAvailableDialects();

  std::string err;
  std::map<unsigned, std::string> argMap;
  if (!veriton::parseArgAssignments(ArgVals, argMap, err)) {
    llvm::errs() << "EVAL_ERROR: " << err << "\n";
    return 2;
  }

  if (EvalSingle) {
    auto mod = veriton::parseMLIRFile(ctx, InputFiles[0], err);
    if (!mod) { llvm::errs() << "EVAL_ERROR: " << err << "\n"; return 2; }
    auto funcs = veriton::listDefinedFuncs(*mod, FuncArg);
    if (funcs.empty()) { llvm::errs() << "EVAL_ERROR: No matching defined functions found\n"; return 2; }
    int worstRc = 0;
    for (const auto &[nm, fn] : funcs) {
      int rc = evalSingleFunc(fn, nm, argMap);
      if (rc == 2) return 2;
      if (rc != 0) worstRc = rc;
    }
    return worstRc;
  }

  if (CheckAxisInfo) {
    auto mod = veriton::parseMLIRFile(ctx, InputFiles[0], err);
    if (!mod) { llvm::errs() << "EVAL_ERROR: " << err << "\n"; return 2; }
    triton::ModuleAxisInfoAnalysis axisAnalysis(*mod);
    for (Operation &op : mod->getBody()->getOperations()) {
      auto fi = dyn_cast<FunctionOpInterface>(op);
      if (!fi || fi.isExternal()) continue;
      std::vector<CVal> args;
      for (unsigned i = 0; i < fi.getNumArguments(); ++i) {
        Type ty = fi.getArgumentTypes()[i];
        if (!isa<IntegerType, IndexType, FloatType, triton::PointerType, RankedTensorType>(ty)) {
          llvm::outs() << "EVAL_UNSUPPORTED: unsupported arg type\n";
          return 2;
        }
        if (argMap.count(i)) args.push_back(parseArgTensor(argMap[i], ty));
        else {
          auto sh = getShape(ty);
          args.push_back(CTensor{sh, getElemTy(ty), std::vector<CElem>(numelOf(sh), {false, 0})});
        }
      }
      EvalState st; st.maxUnroll = UnrollArg;
      std::vector<CVal> rets;
      llvm::DenseMap<Value, CVal> rec;
      if (!ConcreteExec(st).execFunc(&op, args, rets, &rec)) {
        llvm::outs() << "EVAL_UNSUPPORTED: " << st.err << "\n";
        return 2;
      }
      if (st.ub || st.boundHit) continue;
      for (auto &[val, cv] : rec) {
        if (!std::holds_alternative<CTensor>(cv)) continue;
        const auto &tv = std::get<CTensor>(cv);
        if (!isa<IntegerType, IndexType, triton::PointerType>(tv.elemTy)) continue;
        auto *ai = axisAnalysis.getAxisInfo(val);
        if (!ai || ai->getRank() == 0) continue;
        unsigned bw = bitWidthOf(tv.elemTy);
        unsigned ptrStride = isa<triton::PointerType>(tv.elemTy)
                                 ? byteWidthOf(cast<triton::PointerType>(tv.elemTy).getPointeeType())
                                 : 1;
        auto sh = tv.shape;
        if (sh.empty()) sh.push_back(1);
        if (static_cast<int>(sh.size()) != ai->getRank()) continue;
        llvm::SmallVector<size_t, 4> strides(sh.size(), 1);
        for (int d = static_cast<int>(sh.size()) - 2; d >= 0; --d)
          strides[d] = strides[d + 1] * static_cast<size_t>(sh[d + 1]);
        if (auto cval = ai->getConstantValue()) {
          uint64_t exp = maskU(cval->getZExtValue(), bw);
          for (size_t i = 0; i < tv.elems.size(); ++i)
            if (!tv.elems[i].poison && maskU(tv.elems[i].bits, bw) != exp) {
              llvm::outs() << "CONFIRMED_AXISINFO: constantValue mismatch at [" << i << "]\n";
              return 1;
            }
        }
        for (size_t d = 0; d < sh.size(); ++d) {
          int64_t cont = ai->getContiguity(d), div = ai->getDivisibility(d), cons = ai->getConstancy(d);
          for (size_t f = 0; f < tv.elems.size(); ++f) {
            if (tv.elems[f].poison) continue;
            int64_t cd = static_cast<int64_t>((f / strides[d]) % static_cast<size_t>(sh[d]));
            if (cont > 1 && (cd % cont) != 0) {
              size_t bf = f - static_cast<size_t>(cd % cont) * strides[d];
              uint64_t exp = maskU(tv.elems[bf].bits + static_cast<uint64_t>(cd % cont) * ptrStride, bw);
              if (!tv.elems[bf].poison && maskU(tv.elems[f].bits, bw) != exp) {
                llvm::outs() << "CONFIRMED_AXISINFO: contiguity=" << cont << " violated at [" << f << "]: got 0x"
                             << llvm::format_hex_no_prefix(tv.elems[f].bits, 1) << " != expected 0x"
                             << llvm::format_hex_no_prefix(exp, 1) << "\n";
                return 1;
              }
            }
            if (div > 1 && (cd % cont) == 0) {
              if ((maskU(tv.elems[f].bits, bw) % static_cast<uint64_t>(div)) != 0) {
                llvm::outs() << "CONFIRMED_AXISINFO: divisibility=" << div << " violated at [" << f << "]: val=0x"
                             << llvm::format_hex_no_prefix(tv.elems[f].bits, 1) << "\n";
                return 1;
              }
            }
            if (cons > 1 && (cd % cons) != 0) {
              size_t bf = f - static_cast<size_t>(cd % cons) * strides[d];
              if (!tv.elems[bf].poison && maskU(tv.elems[f].bits, bw) != maskU(tv.elems[bf].bits, bw)) {
                llvm::outs() << "CONFIRMED_AXISINFO: constancy=" << cons << " violated at [" << f << "]\n";
                return 1;
              }
            }
          }
        }
      }
    }
    llvm::outs() << "AXISINFO_CONCRETE_OK\n";
    return 0;
  }

  auto compareModules = [&](ModuleOp sMod, ModuleOp tMod) -> int {
    for (const auto &[nm, sf] : veriton::listDefinedFuncs(sMod, FuncArg)) {
      Operation *tf = veriton::findFuncByName(tMod, nm);
      if (!tf) { llvm::errs() << "EVAL_ERROR: missing @" << nm << "\n"; return 2; }
      int rc = comparePair(sf, tf, argMap);
      if (rc != 0) return rc;
    }
    llvm::outs() << "DISAGREE_EQUAL\n";
    return 0;
  };

  if (InputFiles.size() == 2) {
    auto sMod = veriton::parseMLIRFile(ctx, InputFiles[0], err);
    if (!sMod) { llvm::errs() << "EVAL_ERROR: " << err << "\n"; return 2; }
    auto tMod = veriton::parseMLIRFile(ctx, InputFiles[1], err);
    if (!tMod) { llvm::errs() << "EVAL_ERROR: " << err << "\n"; return 2; }
    return compareModules(*sMod, *tMod);
  }

  if (!PassesArg.empty()) {
    auto sMod = veriton::parseMLIRFile(ctx, InputFiles[0], err);
    if (!sMod) { llvm::errs() << "EVAL_ERROR: " << err << "\n"; return 2; }
    OwningOpRef<ModuleOp> tMod = cast<ModuleOp>(sMod->clone());
    bool verifierFailed = false;
    if (!veriton::runPassPipeline(ctx, *tMod, PassesArg, err, verifierFailed)) {
      if (verifierFailed) {
        llvm::outs() << "CONFIRMED_INVALID_MLIR: " << err << "\n";
        return 1;
      }
      llvm::errs() << "EVAL_ERROR: " << err << "\n";
      return 2;
    }
    return compareModules(*sMod, *tMod);
  }

  auto mod = veriton::parseMLIRFile(ctx, InputFiles[0], err);
  if (!mod) { llvm::errs() << "EVAL_ERROR: " << err << "\n"; return 2; }
  Operation *sf = veriton::findFuncByName(*mod, "src");
  Operation *tf = veriton::findFuncByName(*mod, "tgt");
  if (!sf || !tf) { llvm::errs() << "EVAL_ERROR: missing @src/@tgt\n"; return 2; }
  int rc = comparePair(sf, tf, argMap);
  if (rc == 0) llvm::outs() << "DISAGREE_EQUAL\n";
  return rc;
}
