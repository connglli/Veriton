#include "VerifierDetail.h"

#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/Support/Error.h"

#include <chrono>
#include <limits>

using namespace mlir;

namespace veriton {

using namespace verifier_detail;

namespace {

static std::optional<Z3Expr> parsePinnedScalar(Z3Ctx &ctx, const std::string &raw, Type ety) {
  auto sortOpt = mlirScalarToZ3Sort(ctx, ety);
  if (!sortOpt)
    return std::nullopt;
  std::string s = raw;
  size_t a = s.find_first_not_of(" \t");
  size_t b = s.find_last_not_of(" \t");
  if (a == std::string::npos)
    return std::nullopt;
  s = s.substr(a, b - a + 1);
  if (isFP8E4M3FN(ety)) {
    if (s == "nan" || s == "NaN") return ctx.bvVal(0x7F, 8);
    if (s == "-0.0" || s == "-0") return ctx.bvVal(0x80, 8);
    if (s == "0.0" || s == "+0.0" || s == "0") return ctx.bvVal(0x00, 8);
    if (s.rfind("#x", 0) == 0 || s.rfind("0x", 0) == 0 || s.rfind("0X", 0) == 0) {
      uint64_t bits = 0;
      if (!parseU64(llvm::StringRef(s).substr(2), bits, 16))
        return std::nullopt;
      return ctx.bvVal(bits & 0xFFULL, 8);
    }
    if (s.rfind("#b", 0) == 0 || s.rfind("0b", 0) == 0) {
      uint64_t bits = 0;
      if (!parseU64(llvm::StringRef(s).substr(2), bits, 2))
        return std::nullopt;
      return ctx.bvVal(bits & 0xFFULL, 8);
    }
    llvm::APFloat f(llvm::APFloat::Float8E4M3FN());
    auto res = f.convertFromString(s, llvm::APFloat::rmNearestTiesToEven);
    if (!res) {
      llvm::consumeError(res.takeError());
      return std::nullopt;
    }
    return ctx.bvVal(f.bitcastToAPInt().getZExtValue(), 8);
  }
  if (sortOpt->isBV()) {
    unsigned bw = sortOpt->bvSize();
    uint64_t val = 0;
    if (s.rfind("#x", 0) == 0 || s.rfind("0x", 0) == 0 || s.rfind("0X", 0) == 0) {
      if (!parseU64(llvm::StringRef(s).substr(2), val, 16))
        return std::nullopt;
    } else if (s.rfind("#b", 0) == 0 || s.rfind("0b", 0) == 0) {
      if (!parseU64(llvm::StringRef(s).substr(2), val, 2))
        return std::nullopt;
    } else {
      int64_t sval = 0;
      if (parseI64(s, sval, 0))
        val = static_cast<uint64_t>(sval);
      else if (!parseU64(s, val, 0))
        return std::nullopt;
    }
    return ctx.bvVal(val, bw);
  }
  if (sortOpt->isFP()) {
    if (s == "nan" || s == "NaN") return ctx.fpNaN(*sortOpt);
    if (s == "+inf" || s == "inf") return ctx.fpFromDouble(std::numeric_limits<double>::infinity(), *sortOpt);
    if (s == "-inf") return ctx.fpFromDouble(-std::numeric_limits<double>::infinity(), *sortOpt);
    if (s == "-0.0" || s == "-0") return ctx.fpZero(*sortOpt, true);
    if (s == "0.0" || s == "+0.0" || s == "0") return ctx.fpZero(*sortOpt, false);
    if (s.rfind("#x", 0) == 0 || s.rfind("0x", 0) == 0) {
      uint64_t bits = 0;
      if (!parseU64(llvm::StringRef(s).substr(2), bits, 16))
        return std::nullopt;
      return ctx.fpFromBV(ctx.bvVal(bits, mlirScalarBitWidth(ety)), *sortOpt);
    }
    double dv = 0.0;
    if (!parseDouble(s, dv))
      return std::nullopt;
    return ctx.fpFromDouble(dv, *sortOpt);
  }
  return std::nullopt;
}

static std::map<std::string, std::string> extractSingleExecModel(
    const Z3Model &m,
    const std::vector<SymVal> &symArgs,
    const std::vector<SymVal> &rets,
    bool fullTensors = false) {
  std::map<std::string, std::string> out;
  for (size_t i = 0; i < symArgs.size(); ++i) {
    if (std::holds_alternative<TensorVal>(symArgs[i]))
      out["%arg" + std::to_string(i)] = fmtTV(m, std::get<TensorVal>(symArgs[i]), true, fullTensors);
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
  GlobalMemConfig memCfg = analyzeGlobalMem({funcOp}, opts.allowPoisonInput, opts.maxUnroll, hasPinnedPtrArg);
  SharedEnv shared(ctx, memCfg);
  std::vector<Z3Expr> preconds;
  collectUsedGridPreconds({funcOp}, shared, preconds);

  std::vector<SymVal> symArgs;
  std::string errMsg;
  for (unsigned i = 0; i < argTys.size(); ++i) {
    auto v = makeSymbolicArg(ctx, i, argTys[i], fi.getArgAttrDict(i),
                             opts.allowPoisonInput, shared.mem.ptrBits,
                             shared.mem.trackFPRawBits, preconds, errMsg);
    if (!v) {
      res.outcome = ExecOutcome::Error;
      res.reason = errMsg;
      res.elapsedSec = elapsed();
      return res;
    }
    if (opts.pinnedArgs.count(i) && std::holds_alternative<TensorVal>(*v)) {
      const auto &tv = std::get<TensorVal>(*v);
      const std::string &raw = opts.pinnedArgs.at(i);
      if (raw == "poison") {
        for (const auto &e : tv.elems)
          preconds.push_back(e.np.lnot());
      } else {
        auto lit = parsePinnedScalar(ctx, raw, tv.elemType);
        if (!lit) {
          res.outcome = ExecOutcome::Error;
          res.reason = "Failed to parse --arg=" + std::to_string(i) + "=" + raw;
          res.elapsedSec = elapsed();
          return res;
        }
        for (const auto &e : tv.elems) {
          preconds.push_back(e.np);
          Z3Expr eq = isFP8E4M3FN(tv.elemType)
                          ? fp8E4M3FNEqual(ctx, e.val, *lit)
                          : (isa<FloatType>(tv.elemType) ? fpEqual(e.val, *lit)
                                                         : e.val.eq(*lit));
          preconds.push_back(eq);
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
    for (const auto &a : st.approxs) res.reason += " " + a;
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
      res.definedExample = extractSingleExecModel(solver.model(), symArgs, rets, opts.cexFull);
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
      res.ubCounterexample = extractSingleExecModel(solver.model(), symArgs, rets, opts.cexFull);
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
        for (const auto &e : td.shape) poisonConds.push_back(e.np.lnot());
        for (const auto &e : td.strides) poisonConds.push_back(e.np.lnot());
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
        res.poisonCounterexample = extractSingleExecModel(solver.model(), symArgs, rets, opts.cexFull);
      }
      if (rP == Z3_L_UNDEF) {
        res.outcome = ExecOutcome::Unknown;
        res.reason = "Solver unknown on poison check: " + solver.reasonUnknown();
        res.elapsedSec = elapsed();
        return res;
      }
    }
  }

  if (!res.definedReachable && res.ubReachable) {
    res.outcome = ExecOutcome::AlwaysUB;
    res.reason = "Function unconditionally triggers UB (within unroll bound)";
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
