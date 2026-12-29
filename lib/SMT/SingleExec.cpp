#include "VerifierDetail.h"

#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/Support/Error.h"

#include <chrono>
#include <limits>
#include <sstream>

using namespace mlir;

namespace veriton {

using namespace verifier_detail;

namespace {

static const llvm::fltSemantics *getFloatSem(Type ety) {
  if (isa<Float16Type>(ety))
    return &llvm::APFloat::IEEEhalf();
  if (isa<BFloat16Type>(ety))
    return &llvm::APFloat::BFloat();
  if (isa<Float32Type>(ety))
    return &llvm::APFloat::IEEEsingle();
  if (isa<Float64Type>(ety))
    return &llvm::APFloat::IEEEdouble();
  if (isa<Float8E5M2Type>(ety))
    return &llvm::APFloat::Float8E5M2();
  if (isa<Float8E4M3FNType>(ety))
    return &llvm::APFloat::Float8E4M3FN();
  return nullptr;
}

struct PinnedAtom {
  bool isPoison = false;
  bool exactBits = false;
  Z3Expr val;
  std::optional<Z3Expr> rawBV;
};

static std::optional<PinnedAtom> parsePinnedAtom(Z3Ctx &ctx, const std::string &raw, Type ety) {
  auto sortOpt = mlirScalarToZ3Sort(ctx, ety);
  if (!sortOpt)
    return std::nullopt;
  size_t a = raw.find_first_not_of(" \t\r\n");
  if (a == std::string::npos)
    return std::nullopt;
  size_t b = raw.find_last_not_of(" \t\r\n");
  std::string s = raw.substr(a, b - a + 1);
  if (s == "poison")
    return PinnedAtom{true, false, Z3Expr(), std::nullopt};

  bool isFP = isa<FloatType>(ety);
  unsigned bw = sortOpt->isBV() ? sortOpt->bvSize() : mlirScalarBitWidth(ety);

  auto makeFPFromBits = [&](uint64_t bits, bool exact) -> PinnedAtom {
    Z3Expr bv = ctx.bvVal(bits, bw);
    if (isFP8E4M3FN(ety))
      return PinnedAtom{false, exact, bv, bv};
    return PinnedAtom{false, exact, ctx.fpFromBV(bv, *sortOpt), bv};
  };

  if (isFP) {
    const llvm::fltSemantics *sem = getFloatSem(ety);
    if (!sem)
      return std::nullopt;
    if (s.rfind("#x", 0) == 0 || s.rfind("0x", 0) == 0 || s.rfind("0X", 0) == 0) {
      uint64_t bits = 0;
      if (!parseU64(llvm::StringRef(s).substr(2), bits, 16))
        return std::nullopt;
      return makeFPFromBits(bits, true);
    }
    if (s.rfind("#b", 0) == 0 || s.rfind("0b", 0) == 0) {
      uint64_t bits = 0;
      if (!parseU64(llvm::StringRef(s).substr(2), bits, 2))
        return std::nullopt;
      return makeFPFromBits(bits, true);
    }
    if (s.rfind("(_ +zero", 0) == 0)
      return makeFPFromBits(llvm::APFloat::getZero(*sem, false).bitcastToAPInt().getZExtValue(),
                            true);
    if (s.rfind("(_ -zero", 0) == 0)
      return makeFPFromBits(llvm::APFloat::getZero(*sem, true).bitcastToAPInt().getZExtValue(),
                            true);
    if (s.rfind("(_ +oo", 0) == 0) {
      if (isFP8E4M3FN(ety))
        return std::nullopt;
      return makeFPFromBits(llvm::APFloat::getInf(*sem, false).bitcastToAPInt().getZExtValue(),
                            true);
    }
    if (s.rfind("(_ -oo", 0) == 0) {
      if (isFP8E4M3FN(ety))
        return std::nullopt;
      return makeFPFromBits(llvm::APFloat::getInf(*sem, true).bitcastToAPInt().getZExtValue(),
                            true);
    }
    if (s.rfind("(_ NaN", 0) == 0 || s == "nan" || s == "NaN")
      return makeFPFromBits(llvm::APFloat::getNaN(*sem).bitcastToAPInt().getZExtValue(), false);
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
      return makeFPFromBits((sv << (eb + mb)) | (ev << mb) | mv, true);
    }
    if (s == "+inf" || s == "inf") {
      if (isFP8E4M3FN(ety))
        return std::nullopt;
      return makeFPFromBits(llvm::APFloat::getInf(*sem, false).bitcastToAPInt().getZExtValue(),
                            true);
    }
    if (s == "-inf") {
      if (isFP8E4M3FN(ety))
        return std::nullopt;
      return makeFPFromBits(llvm::APFloat::getInf(*sem, true).bitcastToAPInt().getZExtValue(),
                            true);
    }
    llvm::APFloat f(*sem);
    auto res = f.convertFromString(s, llvm::APFloat::rmNearestTiesToEven);
    if (!res) {
      llvm::consumeError(res.takeError());
      return std::nullopt;
    }
    return makeFPFromBits(f.bitcastToAPInt().getZExtValue(), !f.isNaN());
  }

  if (sortOpt->isBV()) {
    llvm::StringRef sr(s);
    llvm::APInt ap(bw, 0);
    if (sr.starts_with("#x") || sr.starts_with("0x") || sr.starts_with("0X")) {
      llvm::StringRef digits = sr.drop_front(2);
      if (digits.empty() || digits.getAsInteger(16, ap))
        return std::nullopt;
      ap = ap.zextOrTrunc(bw);
    } else if (sr.starts_with("#b") || sr.starts_with("0b")) {
      llvm::StringRef digits = sr.drop_front(2);
      if (digits.empty() || digits.getAsInteger(2, ap))
        return std::nullopt;
      ap = ap.zextOrTrunc(bw);
    } else {
      bool neg = sr.starts_with("-");
      llvm::StringRef magStr =
          neg ? sr.drop_front(1) : (sr.starts_with("+") ? sr.drop_front(1) : sr);
      if (magStr.empty())
        return std::nullopt;
      unsigned parseBits = std::max(bw + 1, 65u);
      llvm::APInt mag(parseBits, 0);
      if (magStr.getAsInteger(10, mag))
        return std::nullopt;
      if (neg)
        mag = -mag;
      ap = mag.sextOrTrunc(bw);
    }
    return PinnedAtom{false, true, apIntToBV(ctx, ap), std::nullopt};
  }
  return std::nullopt;
}

static std::optional<std::vector<PinnedAtom>> parsePinnedTensor(Z3Ctx &ctx, const std::string &raw,
                                                                const TensorVal &tv) {
  size_t n = tv.numel();
  size_t a = raw.find_first_not_of(" \t\r\n");
  if (a == std::string::npos)
    return std::nullopt;
  size_t b = raw.find_last_not_of(" \t\r\n");
  std::string trimmed = raw.substr(a, b - a + 1);
  if (!tv.shape.empty() && trimmed.front() == '[') {
    if (trimmed.size() < 2 || trimmed.back() != ']')
      return std::nullopt;
    std::string inner = trimmed.substr(1, trimmed.size() - 2);
    std::vector<PinnedAtom> out;
    int dep = 0;
    bool hasEllipsis = false;
    std::string cur;
    auto flushTok = [&]() -> bool {
      size_t ta = cur.find_first_not_of(" \t\r\n");
      if (ta == std::string::npos)
        return false;
      size_t tb = cur.find_last_not_of(" \t\r\n");
      std::string tok = cur.substr(ta, tb - ta + 1);
      if (tok == "...") {
        hasEllipsis = true;
        return true;
      }
      auto atom = parsePinnedAtom(ctx, tok, tv.elemType);
      if (!atom)
        return false;
      out.push_back(std::move(*atom));
      return true;
    };
    for (char ch : inner) {
      if (ch == '(')
        ++dep;
      else if (ch == ')')
        --dep;
      if (ch == ',' && dep == 0) {
        if (!flushTok())
          return std::nullopt;
        cur.clear();
      } else {
        cur.push_back(ch);
      }
    }
    if (!cur.empty() && !flushTok())
      return std::nullopt;
    if (out.empty() || out.size() > n || (!hasEllipsis && out.size() != n))
      return std::nullopt;
    return out;
  }
  auto atom = parsePinnedAtom(ctx, trimmed, tv.elemType);
  if (!atom)
    return std::nullopt;
  return std::vector<PinnedAtom>(n, *atom);
}

static std::map<std::string, std::string>
extractSingleExecModel(const Z3Model &m, const SharedEnv &shared,
                       const std::array<bool, 3> &usedGrid, const std::vector<SymVal> &symArgs,
                       const std::vector<SymVal> &rets, bool fullTensors = false) {
  std::map<std::string, std::string> out;
  appendUsedGridToModel(m, shared, usedGrid, out);
  for (size_t i = 0; i < symArgs.size(); ++i) {
    if (std::holds_alternative<TensorVal>(symArgs[i]))
      out["%arg" + std::to_string(i)] =
          fmtTV(m, std::get<TensorVal>(symArgs[i]), true, fullTensors);
    else if (std::holds_alternative<TensorDescVal>(symArgs[i]))
      out["%arg" + std::to_string(i)] = fmtTD(m, std::get<TensorDescVal>(symArgs[i]));
    else if (std::holds_alternative<BufferDescVal>(symArgs[i]))
      out["%arg" + std::to_string(i)] = fmtBD(m, std::get<BufferDescVal>(symArgs[i]));
  }
  for (size_t i = 0; i < rets.size(); ++i) {
    if (std::holds_alternative<TensorVal>(rets[i]))
      out["ret_" + std::to_string(i)] = fmtTV(m, std::get<TensorVal>(rets[i]), false, fullTensors);
    else if (std::holds_alternative<TensorDescVal>(rets[i]))
      out["ret_" + std::to_string(i)] = fmtTD(m, std::get<TensorDescVal>(rets[i]));
    else if (std::holds_alternative<BufferDescVal>(rets[i]))
      out["ret_" + std::to_string(i)] = fmtBD(m, std::get<BufferDescVal>(rets[i]));
  }
  return out;
}

} // namespace

ExecResult executeFunction(Operation *funcOp, const ExecOptions &opts) {
  auto t0 = std::chrono::steady_clock::now();
  auto elapsed = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };

  ExecResult res;
  auto fi = dyn_cast<FunctionOpInterface>(funcOp);
  if (!fi || fi.isExternal()) {
    res.outcome = ExecOutcome::Error;
    res.reason = "Operation is not a defined FunctionOpInterface";
    res.elapsedSec = elapsed();
    return res;
  }

  auto argTys = fi.getArgumentTypes();
  bool hasPinnedPtrArg = false;
  for (unsigned i = 0; i < argTys.size(); ++i)
    if (opts.pinnedArgs.count(i) && isa<triton::PointerType>(getElemType(argTys[i])))
      hasPinnedPtrArg = true;

  Z3Ctx ctx;
  GlobalMemConfig memCfg =
      analyzeGlobalMem({funcOp}, opts.allowPoisonInput, opts.maxUnroll, hasPinnedPtrArg);
  SharedEnv shared(ctx, memCfg);
  std::vector<Z3Expr> preconds;
  std::array<bool, 3> usedGrid = collectUsedGridPreconds({funcOp}, shared, preconds);

  std::vector<SymVal> symArgs;
  std::string errMsg;
  for (unsigned i = 0; i < argTys.size(); ++i) {
    auto v = makeSymbolicArg(ctx, i, argTys[i], fi.getArgAttrDict(i), opts.allowPoisonInput,
                             shared.mem.ptrBits, shared.mem.trackFPRawBits, preconds, errMsg);
    if (!v) {
      res.outcome = ExecOutcome::Error;
      res.reason = errMsg;
      res.elapsedSec = elapsed();
      return res;
    }
    if (opts.pinnedArgs.count(i)) {
      if (!std::holds_alternative<TensorVal>(*v)) {
        res.outcome = ExecOutcome::Error;
        res.reason = "Cannot pin non-tensor argument --arg=" + std::to_string(i);
        res.elapsedSec = elapsed();
        return res;
      }
      const auto &tv = std::get<TensorVal>(*v);
      const std::string &raw = opts.pinnedArgs.at(i);
      auto atoms = parsePinnedTensor(ctx, raw, tv);
      if (!atoms) {
        res.outcome = ExecOutcome::Error;
        res.reason = "Failed to parse --arg=" + std::to_string(i) + "=" + raw;
        res.elapsedSec = elapsed();
        return res;
      }
      for (size_t k = 0; k < atoms->size(); ++k) {
        const Elem &e = tv.elems[k];
        const PinnedAtom &pa = (*atoms)[k];
        if (pa.isPoison) {
          if (!opts.allowPoisonInput) {
            res.outcome = ExecOutcome::Error;
            res.reason = "--arg=" + std::to_string(i) + "=poison requires --allow-poison-input";
            res.elapsedSec = elapsed();
            return res;
          }
          preconds.push_back(e.np.lnot());
        } else {
          preconds.push_back(e.np);
          Z3Expr eq =
              isFP8E4M3FN(tv.elemType)
                  ? (pa.exactBits ? e.val.eq(pa.val) : fp8E4M3FNEqual(ctx, e.val, pa.val))
                  : (isa<FloatType>(tv.elemType) ? fpEqual(e.val, pa.val) : e.val.eq(pa.val));
          preconds.push_back(eq);
          if (pa.exactBits && pa.rawBV && e.rawBits)
            preconds.push_back(e.rawBits->eq(*pa.rawBV));
        }
      }
    }
    symArgs.push_back(std::move(*v));
  }

  SymState st(shared, opts.maxUnroll, "exec");
  std::vector<SymVal> rets;
  if (!SymbolicExecutor(st).execFunction(funcOp, symArgs, rets)) {
    res.outcome = ExecOutcome::Error;
    res.reason = st.errorMsg;
    res.elapsedSec = elapsed();
    return res;
  }

  if (!st.approxs.empty()) {
    res.outcome = ExecOutcome::Unknown;
    res.reason = "Approximations used:";
    for (const auto &a : st.approxs)
      res.reason += " " + a;
    res.elapsedSec = elapsed();
    return res;
  }

  Z3Solver solver(ctx, opts.timeoutMs);
  bool solverDirty = false;
  auto prepareSolver = [&]() {
    if (solverDirty)
      solver.reset();
    solver.setTimeout(opts.timeoutMs);
    for (const auto &p : preconds)
      if (!p.isTrue())
        solver.add(p);
    if (!st.hitUnrollBound.isFalse())
      solver.add(st.hitUnrollBound.lnot());
    solverDirty = true;
  };

  if (!st.ub.isTrue()) {
    prepareSolver();
    if (!st.ub.isFalse())
      solver.add(st.ub.lnot());
    Z3_lbool rDef = solver.check();
    if (rDef == Z3_L_TRUE) {
      res.definedReachable = true;
      res.definedExample =
          extractSingleExecModel(solver.model(), shared, usedGrid, symArgs, rets, opts.cexFull);
    }
    if (rDef == Z3_L_UNDEF) {
      res.outcome = ExecOutcome::Unknown;
      res.reason = "Solver unknown on definedness: " + solver.reasonUnknown();
      res.elapsedSec = elapsed();
      return res;
    }
  }

  if (!st.ub.isFalse()) {
    prepareSolver();
    solver.add(st.ub);
    Z3_lbool rUB = solver.check();
    if (rUB == Z3_L_TRUE) {
      res.ubReachable = true;
      res.ubCounterexample =
          extractSingleExecModel(solver.model(), shared, usedGrid, symArgs, rets, opts.cexFull);
    }
    if (rUB == Z3_L_UNDEF) {
      res.outcome = ExecOutcome::Unknown;
      res.reason = "Solver unknown on UB check: " + solver.reasonUnknown();
      res.elapsedSec = elapsed();
      return res;
    }
  }

  if (res.definedReachable && !rets.empty()) {
    std::vector<Z3Expr> poisonConds;
    for (const auto &rv : rets) {
      if (std::holds_alternative<TensorVal>(rv)) {
        for (const auto &e : std::get<TensorVal>(rv).elems)
          poisonConds.push_back(e.np.lnot());
      } else if (std::holds_alternative<TensorDescVal>(rv)) {
        const auto &td = std::get<TensorDescVal>(rv);
        poisonConds.push_back(td.base.np.lnot());
        for (const auto &e : td.shape)
          poisonConds.push_back(e.np.lnot());
        for (const auto &e : td.strides)
          poisonConds.push_back(e.np.lnot());
      } else if (std::holds_alternative<BufferDescVal>(rv)) {
        const auto &bd = std::get<BufferDescVal>(rv);
        poisonConds.push_back(bd.base.np.lnot());
        poisonConds.push_back(bd.numRecords.np.lnot());
      }
    }
    Z3Expr anyPoison = ctx.mkOr(poisonConds);
    if (!anyPoison.isFalse()) {
      prepareSolver();
      if (!st.ub.isFalse())
        solver.add(st.ub.lnot());
      solver.add(anyPoison);
      Z3_lbool rP = solver.check();
      if (rP == Z3_L_TRUE) {
        res.poisonReturnReachable = true;
        res.poisonCounterexample =
            extractSingleExecModel(solver.model(), shared, usedGrid, symArgs, rets, opts.cexFull);
      }
      if (rP == Z3_L_UNDEF) {
        res.outcome = ExecOutcome::Unknown;
        res.reason = "Solver unknown on poison check: " + solver.reasonUnknown();
        res.elapsedSec = elapsed();
        return res;
      }
    }
  }

  bool nonUBHitBound = false;
  if (!res.definedReachable && !st.hitUnrollBound.isFalse() && !st.ub.isTrue()) {
    Z3Sort slotSort = ctx.bvSort(shared.mem.ptrBits - shared.mem.granShift);
    Z3Expr allValid = ctx.constArray(slotSort, ctx.boolVal(true));
    Z3Solver defSolver(ctx, std::min<unsigned>(opts.timeoutMs, 3000));
    for (const auto &p : preconds)
      if (!p.isTrue())
        defSolver.add(p);
    defSolver.add(shared.mem.validRead.eq(allValid));
    defSolver.add(shared.mem.validWrite.eq(allValid));
    if (!st.ub.isFalse())
      defSolver.add(st.ub.lnot());
    nonUBHitBound = (defSolver.check() != Z3_L_FALSE);
  }

  if (!res.definedReachable && res.ubReachable) {
    if (nonUBHitBound) {
      res.outcome = ExecOutcome::Unknown;
      res.reason = "All non-UB executions exceed --unroll=" + std::to_string(opts.maxUnroll) +
                   " (UB reachable on some inputs)";
    } else {
      res.outcome = ExecOutcome::AlwaysUB;
      res.reason = "Function unconditionally triggers UB (within unroll bound)";
    }
  } else if (!res.definedReachable && !res.ubReachable) {
    res.outcome = ExecOutcome::Unknown;
    res.reason = "No terminating path within --unroll=" + std::to_string(opts.maxUnroll);
  } else if (res.ubReachable) {
    res.outcome = ExecOutcome::UBReachable;
    res.reason = "Defined executions exist, but UB is reachable on some inputs";
  } else {
    res.outcome = ExecOutcome::DefinedAndUBFree;
    res.reason = "Function is UB-free (within unroll bound)";
  }
  res.elapsedSec = elapsed();
  return res;
}

} // namespace veriton
