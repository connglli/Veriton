#include "VerifierDetail.h"

#include "mlir/Interfaces/FunctionInterfaces.h"

#include <chrono>
#include <unordered_set>

using namespace mlir;

namespace veriton {

using namespace verifier_detail;

namespace {

struct RetPairKey {
  Z3_ast sv, snp, saz, tv, tnp, taz;
  bool operator==(const RetPairKey &) const = default;
};

struct RetPairKeyHash {
  size_t operator()(const RetPairKey &k) const {
    auto mix = [](size_t h, const void *p) {
      return h ^ (std::hash<const void *>{}(p) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
    };
    size_t h = std::hash<const void *>{}(k.sv);
    h = mix(h, k.snp);
    h = mix(h, k.saz);
    h = mix(h, k.tv);
    h = mix(h, k.tnp);
    h = mix(h, k.taz);
    return h;
  }
};

} // namespace

VerifyResult verifyFunctions(Operation *srcFunc, Operation *tgtFunc, const VerifyOptions &opts) {
  auto t0 = std::chrono::steady_clock::now();
  auto elapsed = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };

  auto srcFI = dyn_cast<FunctionOpInterface>(srcFunc);
  auto tgtFI = dyn_cast<FunctionOpInterface>(tgtFunc);
  if (!srcFI || !tgtFI)
    return {VerifyStatus::Error, "Operations are not FunctionOpInterface", {}, elapsed()};
  if (srcFI.isExternal() || tgtFI.isExternal())
    return {VerifyStatus::Error, "Cannot verify external function declaration", {}, elapsed()};

  auto srcArgTys = srcFI.getArgumentTypes();
  auto tgtArgTys = tgtFI.getArgumentTypes();
  auto srcResTys = srcFI.getResultTypes();
  auto tgtResTys = tgtFI.getResultTypes();
  if (srcArgTys.size() != tgtArgTys.size())
    return {VerifyStatus::Error, "Argument count mismatch", {}, elapsed()};
  if (srcResTys.size() != tgtResTys.size())
    return {VerifyStatus::Error, "Return count mismatch", {}, elapsed()};
  for (unsigned i = 0; i < srcArgTys.size(); ++i) {
    if (!typesStructurallyCompatible(srcArgTys[i], tgtArgTys[i]))
      return {
          VerifyStatus::Error, "Argument " + std::to_string(i) + " type mismatch", {}, elapsed()};
  }
  for (unsigned i = 0; i < srcResTys.size(); ++i) {
    if (!typesStructurallyCompatible(srcResTys[i], tgtResTys[i]))
      return {VerifyStatus::Error, "Return " + std::to_string(i) + " type mismatch", {}, elapsed()};
  }

  Z3Ctx ctx;
  unsigned srcUnroll = opts.srcUnroll ? opts.srcUnroll : opts.maxUnroll;
  unsigned tgtUnroll = opts.tgtUnroll ? opts.tgtUnroll : opts.maxUnroll;
  GlobalMemConfig memCfg =
      analyzeGlobalMem({srcFunc, tgtFunc}, opts.allowPoisonInput, std::max(srcUnroll, tgtUnroll));
  SharedEnv shared(ctx, memCfg);
  std::vector<Z3Expr> preconds;
  std::array<bool, 3> usedGrid = collectUsedGridPreconds({srcFunc, tgtFunc}, shared, preconds);

  std::vector<SymVal> symArgs;
  std::string errMsg;
  for (unsigned i = 0; i < srcArgTys.size(); ++i) {
    auto v = makeSymbolicArg(ctx, i, srcArgTys[i], srcFI.getArgAttrDict(i), opts.allowPoisonInput,
                             shared.mem.ptrBits, shared.mem.trackFPRawBits, preconds, errMsg);
    if (!v)
      return {VerifyStatus::Error, errMsg, {}, elapsed()};
    symArgs.push_back(std::move(*v));
  }

  SymState srcSt(shared, srcUnroll, "src");
  SymState tgtSt(shared, tgtUnroll, "tgt");
  // Strengthening tt.divisibility/tt.contiguity/tt.constancy on @tgt adds a stricter
  // precondition (UB when violated).
  for (unsigned i = 0; i < tgtArgTys.size(); ++i) {
    DictionaryAttr tgtAttrs = tgtFI.getArgAttrDict(i);
    if (!tgtAttrs || !std::holds_alternative<TensorVal>(symArgs[i]))
      continue;
    std::vector<Z3Expr> hintUBs;
    collectArgHintConstraints(ctx, std::get<TensorVal>(symArgs[i]), tgtAttrs,
                              /*isTargetUB=*/true, /*skipScalarDiv=*/false, hintUBs);
    for (const auto &u : hintUBs)
      tgtSt.addUB(u);
  }
  std::vector<SymVal> srcRets, tgtRets;
  if (!SymbolicExecutor(srcSt).execFunction(srcFunc, symArgs, srcRets))
    return {VerifyStatus::Error, "src: " + srcSt.errorMsg, {}, elapsed()};
  if (!SymbolicExecutor(tgtSt).execFunction(tgtFunc, symArgs, tgtRets))
    return {VerifyStatus::Error, "tgt: " + tgtSt.errorMsg, {}, elapsed()};

  if (!srcSt.approxs.empty() || !tgtSt.approxs.empty()) {
    std::string msg = "Approximations used:";
    std::vector<std::string> seen;
    auto addTag = [&](const std::string &a) {
      if (std::find(seen.begin(), seen.end(), a) == seen.end()) {
        seen.push_back(a);
        msg += " " + a;
      }
    };
    for (const auto &a : srcSt.approxs)
      addTag(a);
    for (const auto &a : tgtSt.approxs)
      addTag(a);
    return {VerifyStatus::Unknown, msg, {}, elapsed()};
  }

  if (!srcResTys.empty() && srcRets.size() != srcResTys.size() && srcSt.ub.isFalse() &&
      srcSt.hitUnrollBound.isFalse())
    return {VerifyStatus::Error, "src: Function did not produce return values", {}, elapsed()};
  if (!tgtResTys.empty() && tgtRets.size() != tgtResTys.size() && tgtSt.ub.isFalse() &&
      tgtSt.hitUnrollBound.isFalse())
    return {VerifyStatus::Error, "tgt: Function did not produce return values", {}, elapsed()};

  // Syntactic fast-path: build return and memory queries before allocating Z3Solver
  // so syntactically identical transformations finish with zero solver calls.
  bool needUBCheck = !tgtSt.ub.isFalse() && tgtSt.ub.raw() != srcSt.ub.raw();

  std::vector<Z3Expr> viols;
  std::vector<Z3Expr> poisonViols;
  if (!srcRets.empty() && !tgtRets.empty()) {
    if (srcRets.size() != tgtRets.size())
      return {VerifyStatus::Error, "Return value count mismatch", {}, elapsed()};
    std::unordered_set<RetPairKey, RetPairKeyHash> seenPairs;
    auto addScalarRef = [&](const Elem &se, const Elem &te, Type ty) {
      Z3Expr pViol = se.np.land(te.np.lnot());
      Z3Expr vViol = se.np.land(te.np).land(elemValRefines(ctx, se, te, ty).lnot());
      poisonViols.push_back(pViol);
      viols.push_back(pViol.lor(vViol));
    };
    for (size_t i = 0; i < srcRets.size(); ++i) {
      if (srcRets[i].index() != tgtRets[i].index())
        return {VerifyStatus::Error, "Return value kind mismatch", {}, elapsed()};
      if (std::holds_alternative<TensorVal>(srcRets[i])) {
        const auto &sr = std::get<TensorVal>(srcRets[i]);
        const auto &tr = std::get<TensorVal>(tgtRets[i]);
        if (sr.numel() != tr.numel())
          return {VerifyStatus::Incorrect, "Return element count mismatch", {}, elapsed()};
        if (sr.numel() > 1)
          seenPairs.clear();
        for (size_t k = 0; k < sr.numel(); ++k) {
          const Elem &se = sr.elems[k];
          const Elem &te = tr.elems[k];
          if (sr.numel() > 1) {
            RetPairKey pk{se.val.raw(), se.np.raw(), se.anyZero ? se.anyZero->raw() : nullptr,
                          te.val.raw(), te.np.raw(), te.anyZero ? te.anyZero->raw() : nullptr};
            if (!seenPairs.insert(pk).second)
              continue;
          }
          addScalarRef(se, te, sr.elemType);
        }
      } else if (std::holds_alternative<TensorDescVal>(srcRets[i])) {
        const auto &sd = std::get<TensorDescVal>(srcRets[i]);
        const auto &td = std::get<TensorDescVal>(tgtRets[i]);
        if (sd.blockShape != td.blockShape || sd.shape.size() != td.shape.size() ||
            sd.strides.size() != td.strides.size() || sd.elemType != td.elemType)
          return {
              VerifyStatus::Incorrect, "Tensor descriptor return metadata mismatch", {}, elapsed()};
        Type i32Ty = IntegerType::get(srcFunc->getContext(), 32);
        Type i64Ty = IntegerType::get(srcFunc->getContext(), 64);
        addScalarRef(sd.base, td.base, i64Ty);
        for (size_t d = 0; d < sd.shape.size(); ++d)
          addScalarRef(sd.shape[d], td.shape[d], i32Ty);
        for (size_t d = 0; d < sd.strides.size(); ++d)
          addScalarRef(sd.strides[d], td.strides[d], i64Ty);
        viols.push_back(sd.padNaN.ne(td.padNaN));
      } else if (std::holds_alternative<BufferDescVal>(srcRets[i])) {
        const auto &sb = std::get<BufferDescVal>(srcRets[i]);
        const auto &tb = std::get<BufferDescVal>(tgtRets[i]);
        Type i32Ty = IntegerType::get(srcFunc->getContext(), 32);
        Type i64Ty = IntegerType::get(srcFunc->getContext(), 64);
        addScalarRef(sb.base, tb.base, i64Ty);
        addScalarRef(sb.numRecords, tb.numRecords, i32Ty);
      } else if (std::holds_alternative<AsyncTokenVal>(srcRets[i])) {
        continue;
      } else {
        return {VerifyStatus::Error, "Unsupported non-tensor return value kind", {}, elapsed()};
      }
    }
  }
  Z3Expr anyRetViol = ctx.mkOr(viols);
  bool needRetCheck = !anyRetViol.isFalse();

  MemoryRefinementQuery mq;
  bool needMemCheck = false;
  if (opts.checkMemory && !srcSt.mem.identicalGlobalTo(tgtSt.mem)) {
    mq = srcSt.mem.buildGlobalRefinementMismatch(tgtSt.mem);
    needMemCheck = mq.hasWrites && !mq.mismatchCond.isFalse();
  }

  Z3Expr volMismatch = srcSt.mem.buildVolatileMismatch(tgtSt.mem);
  bool needVolCheck = !volMismatch.isFalse();

  SMTStats stats;
  stats.memGranularity = memCfg.granularity;
  stats.ptrBits = memCfg.ptrBits;
  std::vector<std::pair<std::string, std::string>> smtQueries;
  auto finish = [&](VerifyStatus st, std::string why,
                    std::map<std::string, std::string> cex = {}) -> VerifyResult {
    return VerifyResult{st,
                        std::move(why),
                        std::move(cex),
                        elapsed(),
                        std::move(stats),
                        std::move(smtQueries),
                        /*hasSmtStats=*/true};
  };

  // Guard against vacuous proofs where every defined execution hits the unroll bound
  // (e.g., a static loop with trip count > --unroll or a CFG loop that never returns).
  // Setting validRead/validWrite to all-true is equisatisfiable (they appear only
  // with positive polarity in !srcSt.ub) and avoids bit-blasting large memory arrays.
  auto isVacuousUnrollBound = [&]() -> bool {
    if (srcSt.hitUnrollBound.isFalse() && tgtSt.hitUnrollBound.isFalse())
      return false;
    if (srcSt.ub.isTrue())
      return false;
    Z3Sort slotSort = ctx.bvSort(shared.mem.ptrBits - shared.mem.granShift);
    Z3Expr allValid = ctx.constArray(slotSort, ctx.boolVal(true));
    auto addBase = [&](Z3Solver &s) {
      for (const auto &p : preconds)
        if (!p.isTrue())
          s.add(p);
      s.add(shared.mem.validRead.eq(allValid));
      s.add(shared.mem.validWrite.eq(allValid));
      if (!srcSt.ub.isFalse())
        s.add(srcSt.ub.lnot());
    };
    if (!srcSt.hitUnrollBound.isTrue() && !tgtSt.hitUnrollBound.isTrue()) {
      Z3Solver boundSolver(ctx, std::min<unsigned>(opts.timeoutMs, 3000));
      addBase(boundSolver);
      if (!srcSt.hitUnrollBound.isFalse())
        boundSolver.add(srcSt.hitUnrollBound.lnot());
      if (!tgtSt.hitUnrollBound.isFalse())
        boundSolver.add(tgtSt.hitUnrollBound.lnot());
      if (boundSolver.check() == Z3_L_TRUE)
        return false;
    }
    Z3Solver defSolver(ctx, std::min<unsigned>(opts.timeoutMs, 3000));
    addBase(defSolver);
    return defSolver.check() != Z3_L_FALSE;
  };

  if (!needUBCheck && !needRetCheck && !needMemCheck && !needVolCheck) {
    if (isVacuousUnrollBound())
      return finish(VerifyStatus::Unknown,
                    "All defined executions exceed unroll bound; increase --unroll");
    stats.syntacticFastPath = true;
    return finish(VerifyStatus::Correct, "Transformation seems to be correct!");
  }

  // Reuse one scope-0 Z3Solver across checks via reset() so Z3 runs full
  // non-incremental tactics without rebuilding tactic objects or pushing scopes.
  Z3Solver solver(ctx, opts.timeoutMs);
  bool solverDirty = false;
  auto prepareSolver = [&](unsigned timeoutMs) {
    if (solverDirty)
      solver.reset();
    solver.setTimeout(timeoutMs);
    for (const auto &p : preconds)
      if (!p.isTrue())
        solver.add(p);
    if (!srcSt.hitUnrollBound.isFalse())
      solver.add(srcSt.hitUnrollBound.lnot());
    if (!tgtSt.hitUnrollBound.isFalse())
      solver.add(tgtSt.hitUnrollBound.lnot());
    if (!srcSt.ub.isFalse())
      solver.add(srcSt.ub.lnot());
    solverDirty = true;
  };
  auto runCheck = [&](const char *label, Z3Solver &s) -> Z3_lbool {
    ++stats.solverChecks;
    if (opts.dumpSMT)
      smtQueries.emplace_back(label, s.toSMTLIB2());
    Z3_lbool r = s.check();
    if (opts.smtStats)
      stats.z3Stats = s.statsString();
    return r;
  };

  auto tryUFFastPath = [&](const char *label, const Z3Expr &query) -> bool {
    FPAbstractor fpAbs(ctx);
    Z3Expr absQuery = fpAbs.abstractExpr(query);
    if (!fpAbs.abstractedAny)
      return false;
    Z3Expr simpQuery = absQuery.simplify();
    if (simpQuery.isFalse()) {
      ++stats.ufFastPathHits;
      return true;
    }
    Z3Solver ufSolver(ctx, std::min<unsigned>(opts.timeoutMs, 80));
    for (const auto &p : preconds)
      if (!p.isTrue())
        ufSolver.add(fpAbs.abstractExpr(p));
    if (!srcSt.hitUnrollBound.isFalse())
      ufSolver.add(fpAbs.abstractExpr(srcSt.hitUnrollBound.lnot()));
    if (!tgtSt.hitUnrollBound.isFalse())
      ufSolver.add(fpAbs.abstractExpr(tgtSt.hitUnrollBound.lnot()));
    if (!srcSt.ub.isFalse())
      ufSolver.add(fpAbs.abstractExpr(srcSt.ub.lnot()));
    ufSolver.add(simpQuery);
    if (runCheck(label, ufSolver) == Z3_L_FALSE) {
      ++stats.ufFastPathHits;
      return true;
    }
    return false;
  };

  // Check 1: Target UB
  if (needUBCheck) {
    prepareSolver(opts.timeoutMs);
    solver.add(tgtSt.ub);
    Z3_lbool rUB = runCheck("target_ub", solver);
    if (rUB == Z3_L_TRUE) {
      auto cex = extractCex(ctx, solver.model(), symArgs, srcRets, tgtRets, opts.cexFull, false,
                            &shared, &usedGrid);
      return finish(VerifyStatus::Incorrect,
                    "Source is more defined than target (target triggered UB)", std::move(cex));
    }
    if (rUB == Z3_L_UNDEF)
      return finish(VerifyStatus::Unknown, "Solver unknown on UB: " + solver.reasonUnknown());
  }

  // Check 2: Return values (with sound-for-UNSAT uninterpreted FP fast path before
  // exact IEEE-754 bit-blasting; if a value mismatch is found and poison mismatch is
  // syntactically possible, briefly probe poison first to match Alive2 priority).
  if (needRetCheck) {
    bool provenByUF = tryUFFastPath("return_uf_fastpath", anyRetViol);
    if (!provenByUF) {
      Z3_lbool rVal = Z3_L_UNDEF;
      if (viols.size() > 16) {
        for (const auto &v : viols) {
          if (!v.isFalse()) {
            prepareSolver(std::min<unsigned>(opts.timeoutMs, 200));
            solver.add(v);
            if (runCheck("return_lane0_probe", solver) == Z3_L_TRUE)
              rVal = Z3_L_TRUE;
            break;
          }
        }
      }
      if (rVal != Z3_L_TRUE) {
        prepareSolver(opts.timeoutMs);
        solver.add(anyRetViol);
        rVal = runCheck("return_values", solver);
      }
      if (rVal == Z3_L_TRUE) {
        Z3Model m = solver.model();
        auto cex =
            extractCex(ctx, m, symArgs, srcRets, tgtRets, opts.cexFull, true, &shared, &usedGrid);
        bool isPoison = false;
        auto checkElemPoison = [&](const Elem &se, const Elem &te) {
          if (m.eval(se.np).isTrue() && m.eval(te.np).isFalse())
            isPoison = true;
        };
        for (size_t i = 0; i < srcRets.size(); ++i) {
          if (std::holds_alternative<TensorVal>(srcRets[i])) {
            const auto &sr = std::get<TensorVal>(srcRets[i]);
            const auto &tr = std::get<TensorVal>(tgtRets[i]);
            for (size_t k = 0; k < sr.numel(); ++k)
              checkElemPoison(sr.elems[k], tr.elems[k]);
          } else if (std::holds_alternative<TensorDescVal>(srcRets[i])) {
            const auto &sd = std::get<TensorDescVal>(srcRets[i]);
            const auto &td = std::get<TensorDescVal>(tgtRets[i]);
            checkElemPoison(sd.base, td.base);
            for (size_t d = 0; d < sd.shape.size(); ++d)
              checkElemPoison(sd.shape[d], td.shape[d]);
            for (size_t d = 0; d < sd.strides.size(); ++d)
              checkElemPoison(sd.strides[d], td.strides[d]);
          } else if (std::holds_alternative<BufferDescVal>(srcRets[i])) {
            const auto &sb = std::get<BufferDescVal>(srcRets[i]);
            const auto &tb = std::get<BufferDescVal>(tgtRets[i]);
            checkElemPoison(sb.base, tb.base);
            checkElemPoison(sb.numRecords, tb.numRecords);
          }
        }
        if (!isPoison) {
          Z3Expr anyPoison = ctx.mkOr(poisonViols);
          if (!anyPoison.isFalse()) {
            prepareSolver(std::min<unsigned>(opts.timeoutMs, 500));
            solver.add(anyPoison);
            if (runCheck("return_poison_probe", solver) == Z3_L_TRUE) {
              cex = extractCex(ctx, solver.model(), symArgs, srcRets, tgtRets, opts.cexFull, true,
                               &shared, &usedGrid);
              isPoison = true;
            }
          }
        }
        return finish(VerifyStatus::Incorrect,
                      isPoison ? "Target is more poisonous than source" : "Value mismatch",
                      std::move(cex));
      }
      if (rVal == Z3_L_UNDEF)
        return finish(VerifyStatus::Unknown,
                      "Solver unknown on return values: " + solver.reasonUnknown());
    }
  }

  // Check 3: Global memory (with sound-for-UNSAT uninterpreted FP fast path)
  if (needMemCheck && !tryUFFastPath("memory_uf_fastpath", mq.mismatchCond)) {
    prepareSolver(opts.timeoutMs);
    solver.add(mq.mismatchCond);
    Z3_lbool rMem = runCheck("global_memory", solver);
    if (rMem == Z3_L_TRUE) {
      Z3Model m = solver.model();
      auto cex =
          extractCex(ctx, m, symArgs, srcRets, tgtRets, opts.cexFull, false, &shared, &usedGrid);
      cex["mem_probe_addr"] = m.eval(mq.probeAddr).str();
      cex["src_mem_byte"] = m.eval(mq.srcByte).str();
      cex["tgt_mem_byte"] = m.eval(mq.tgtByte).str();
      cex["tgt_mem_np"] = m.eval(mq.tgtNp).str();
      return finish(VerifyStatus::Incorrect, "Mismatch in global memory", std::move(cex));
    }
    if (rMem == Z3_L_UNDEF)
      return finish(VerifyStatus::Unknown, "Solver unknown on memory: " + solver.reasonUnknown());
  }

  // Check 4: Volatile memory access trace
  if (needVolCheck) {
    prepareSolver(opts.timeoutMs);
    solver.add(volMismatch);
    Z3_lbool rVol = runCheck("volatile_trace", solver);
    if (rVol == Z3_L_TRUE) {
      auto cex = extractCex(ctx, solver.model(), symArgs, srcRets, tgtRets, opts.cexFull, false,
                            &shared, &usedGrid);
      return finish(VerifyStatus::Incorrect, "Volatile memory access mismatch", std::move(cex));
    }
    if (rVol == Z3_L_UNDEF)
      return finish(VerifyStatus::Unknown,
                    "Solver unknown on volatile accesses: " + solver.reasonUnknown());
  }

  if (isVacuousUnrollBound())
    return finish(VerifyStatus::Unknown,
                  "All defined executions exceed unroll bound; increase --unroll");

  return finish(VerifyStatus::Correct, "Transformation seems to be correct!");
}

} // namespace veriton
