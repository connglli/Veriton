// Z3 solver construction and Alive2-style pre-solving tactic pipeline for Veriton.
// Dispatches quantifier-free BV / FPBV queries to Z3's bit-blasting SAT tactics
// (qfbv / qffpbv) and simplifies array/UF queries before falling back to smt.

#include "veriton/Z3Wrap.h"

namespace veriton {

namespace {

struct TacticRef {
  Z3_context c;
  Z3_tactic t;
  TacticRef(Z3_context ctx, Z3_tactic tac) : c(ctx), t(tac) {
    if (t)
      Z3_tactic_inc_ref(c, t);
  }
  ~TacticRef() {
    if (t)
      Z3_tactic_dec_ref(c, t);
  }
  TacticRef(const TacticRef &) = delete;
  TacticRef &operator=(const TacticRef &) = delete;
  TacticRef(TacticRef &&o) noexcept : c(o.c), t(o.t) { o.t = nullptr; }
};

struct ProbeRef {
  Z3_context c;
  Z3_probe p;
  ProbeRef(Z3_context ctx, Z3_probe pr) : c(ctx), p(pr) {
    if (p)
      Z3_probe_inc_ref(c, p);
  }
  ~ProbeRef() {
    if (p)
      Z3_probe_dec_ref(c, p);
  }
  ProbeRef(const ProbeRef &) = delete;
  ProbeRef &operator=(const ProbeRef &) = delete;
  ProbeRef(ProbeRef &&o) noexcept : c(o.c), p(o.p) { o.p = nullptr; }
};

static TacticRef mkTactic(Z3_context c, const char *name) {
  return TacticRef(c, Z3_mk_tactic(c, name));
}

static TacticRef andThen(Z3_context c, const TacticRef &a, const TacticRef &b) {
  return TacticRef(c, Z3_tactic_and_then(c, a.t, b.t));
}

static TacticRef condTactic(Z3_context c, const ProbeRef &p,
                            const TacticRef &t1, const TacticRef &t2) {
  return TacticRef(c, Z3_tactic_cond(c, p.p, t1.t, t2.t));
}

static Z3_solver buildTacticSolver(Z3_context c) {
  // Configured simplify pass (matches Alive2's algebraic/ite/bv rewrites).
  TacticRef simpBase = mkTactic(c, "simplify");
  Z3_params sp = Z3_mk_params(c);
  Z3_params_inc_ref(c, sp);
  Z3_params_set_bool(c, sp, Z3_mk_string_symbol(c, "elim_and"), true);
  Z3_params_set_bool(c, sp, Z3_mk_string_symbol(c, "bv_ite2id"), true);
  Z3_params_set_bool(c, sp, Z3_mk_string_symbol(c, "flat"), true);
  TacticRef simp(c, Z3_tactic_using_params(c, simpBase.t, sp));
  Z3_params_dec_ref(c, sp);

  TacticRef propVals = mkTactic(c, "propagate-values");
  TacticRef qfbv = mkTactic(c, "qfbv");
  TacticRef qffpbvBase = mkTactic(c, "qffpbv");
  Z3_params fpParams = Z3_mk_params(c);
  Z3_params_inc_ref(c, fpParams);
  // Prefer false-phase assignments so FP counterexamples favor finite/zero values over NaNs.
  Z3_params_set_symbol(c, fpParams, Z3_mk_string_symbol(c, "phase"),
                       Z3_mk_string_symbol(c, "always_false"));
  TacticRef qffpbv(c, Z3_tactic_using_params(c, qffpbvBase.t, fpParams));
  Z3_params_dec_ref(c, fpParams);
  TacticRef solveEqs = mkTactic(c, "solve-eqs");
  TacticRef smt = mkTactic(c, "smt");

  ProbeRef isQFBV(c, Z3_mk_probe(c, "is-qfbv"));
  ProbeRef isQFFPBV(c, Z3_mk_probe(c, "is-qffpbv"));

  // General fallback for arrays/UFs: solve-eqs + simplify -> smt.
  TacticRef arrayFallback = andThen(c, andThen(c, solveEqs, simp), smt);
  TacticRef fpOrFallback = condTactic(c, isQFFPBV, qffpbv, arrayFallback);
  TacticRef dispatch = condTactic(c, isQFBV, qfbv, fpOrFallback);
  TacticRef pipeline = andThen(c, andThen(c, simp, propVals), dispatch);

  return Z3_mk_solver_from_tactic(c, pipeline.t);
}

} // namespace

Z3Solver::Z3Solver(Z3Ctx &ctx, unsigned timeoutMs) : ctx_(ctx.raw()) {
  s_ = buildTacticSolver(ctx_);
  Z3_solver_inc_ref(ctx_, s_);
  setTimeout(timeoutMs);
}

Z3Solver::~Z3Solver() {
  if (s_)
    Z3_solver_dec_ref(ctx_, s_);
}

void Z3Solver::setTimeout(unsigned timeoutMs) {
  Z3_params p = Z3_mk_params(ctx_);
  Z3_params_inc_ref(ctx_, p);
  Z3_params_set_uint(ctx_, p, Z3_mk_string_symbol(ctx_, "timeout"), timeoutMs);
  Z3_solver_set_params(ctx_, s_, p);
  Z3_params_dec_ref(ctx_, p);
}

} // namespace veriton
