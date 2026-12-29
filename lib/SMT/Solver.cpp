// Z3 solver construction and Alive2-style pre-solving tactic pipeline for Veriton.
// Dispatches quantifier-free BV / FPBV queries to Z3's bit-blasting SAT tactics
// (qfbv / qffpbv) and simplifies array/UF queries before falling back to smt.

#include "veriton/Z3Wrap.h"

#include <algorithm>
#include <unordered_map>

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

static TacticRef condTactic(Z3_context c, const ProbeRef &p, const TacticRef &t1,
                            const TacticRef &t2) {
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
  TacticRef ctxSimpBase = mkTactic(c, "ctx-simplify");
  TacticRef skip = mkTactic(c, "skip");
  TacticRef ctxSimpBounded(c, Z3_tactic_try_for(c, ctxSimpBase.t, 200));
  TacticRef ctxSimp(c, Z3_tactic_or_else(c, ctxSimpBounded.t, skip.t));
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
  ProbeRef goalSize(c, Z3_mk_probe(c, "size"));
  ProbeRef thresh(c, Z3_probe_const(c, 2000.0));
  ProbeRef isLargeGoal(c, Z3_probe_gt(c, goalSize.p, thresh.p));

  // For small QFBV / QFFPBV goals, run a bounded ctx-simplify before bit-blasting
  // so contextual select/if rewrites collapse cleanly. For very large QFBV goals
  // (e.g. 1024-lane tensors), try word-level smt briefly before eager bit-blasting.
  TacticRef smtFast(c, Z3_tactic_try_for(c, smt.t, 1500));
  TacticRef largeQFBV(c, Z3_tactic_or_else(c, smtFast.t, qfbv.t));
  TacticRef smallQFBV = andThen(c, ctxSimp, qfbv);
  TacticRef qfbvDispatch = condTactic(c, isLargeGoal, largeQFBV, smallQFBV);
  TacticRef smallQFFPBV = andThen(c, ctxSimp, qffpbv);
  TacticRef qffpbvDispatch = condTactic(c, isLargeGoal, qffpbv, smallQFFPBV);

  // General fallback for arrays/UFs: solve-eqs + simplify -> smt.
  TacticRef arrayFallback = andThen(c, andThen(c, solveEqs, simp), smt);
  TacticRef fpOrFallback = condTactic(c, isQFFPBV, qffpbvDispatch, arrayFallback);
  TacticRef dispatch = condTactic(c, isQFBV, qfbvDispatch, fpOrFallback);
  TacticRef pipeline = andThen(c, andThen(c, simp, propVals), dispatch);

  return Z3_mk_solver_from_tactic(c, pipeline.t);
}

} // namespace

Z3Solver::Z3Solver(Z3Ctx &ctx, unsigned timeoutMs) : ctx_(ctx.raw()), timeoutMs_(timeoutMs) {
  s_ = buildTacticSolver(ctx_);
  Z3_solver_inc_ref(ctx_, s_);
  setTimeout(timeoutMs_);
}

Z3Solver::~Z3Solver() {
  if (s_)
    Z3_solver_dec_ref(ctx_, s_);
}

void Z3Solver::reset() {
  // Rebuild the tactic solver rather than calling Z3_solver_reset(): in Z3 5.5,
  // resetting a solver built from try_for/or_else tactics can retain stale state
  // across queries and yield invalid SAT models.
  if (s_)
    Z3_solver_dec_ref(ctx_, s_);
  s_ = buildTacticSolver(ctx_);
  Z3_solver_inc_ref(ctx_, s_);
  setTimeout(timeoutMs_);
}

void Z3Solver::setTimeout(unsigned timeoutMs) {
  timeoutMs_ = timeoutMs;
  Z3_params p = Z3_mk_params(ctx_);
  Z3_params_inc_ref(ctx_, p);
  Z3_params_set_uint(ctx_, p, Z3_mk_string_symbol(ctx_, "timeout"), timeoutMs);
  Z3_solver_set_params(ctx_, s_, p);
  Z3_params_dec_ref(ctx_, p);
}

std::string Z3Solver::toSMTLIB2() const {
  const char *s = Z3_solver_to_string(ctx_, s_);
  return s ? std::string(s) : "";
}

std::string Z3Solver::statsString() const {
  Z3_stats st = Z3_solver_get_statistics(ctx_, s_);
  if (!st)
    return "";
  Z3_stats_inc_ref(ctx_, st);
  const char *s = Z3_stats_to_string(ctx_, st);
  std::string out = s ? std::string(s) : "";
  Z3_stats_dec_ref(ctx_, st);
  return out;
}

std::string z3VersionString() {
  unsigned maj = 0, min = 0, bld = 0, rev = 0;
  Z3_get_version(&maj, &min, &bld, &rev);
  return std::to_string(maj) + "." + std::to_string(min) + "." + std::to_string(bld);
}

Z3Expr FPAbstractor::abstractExpr(const Z3Expr &e) {
  pinnedInputs.push_back(e);
  Z3_context c = ctx.raw();

  auto getOrMakeUF = [&](Z3_decl_kind dk, const std::vector<Z3_ast> &args,
                         Z3_sort retSort) -> Z3_func_decl {
    std::string key = "fpa_" + std::to_string(static_cast<int>(dk));
    for (Z3_ast a : args) {
      key += "_";
      key += std::to_string(Z3_get_sort_id(c, Z3_get_sort(c, a)));
    }
    key += "->";
    key += std::to_string(Z3_get_sort_id(c, retSort));
    for (const auto &[k, decl] : ufTable)
      if (k == key)
        return decl;
    std::vector<Z3_sort> dom;
    dom.reserve(args.size());
    for (Z3_ast a : args)
      dom.push_back(Z3_get_sort(c, a));
    Z3_symbol sym = Z3_mk_string_symbol(c, ("uf_abs_" + std::to_string(ufTable.size())).c_str());
    Z3_func_decl d =
        Z3_mk_func_decl(c, sym, static_cast<unsigned>(dom.size()), dom.data(), retSort);
    ufTable.emplace_back(std::move(key), d);
    return d;
  };

  auto rec = [&](auto &self, Z3_ast a) -> Z3_ast {
    if (auto it = memo.find(a); it != memo.end())
      return it->second.raw();
    if (Z3_get_ast_kind(c, a) != Z3_APP_AST) {
      memo.emplace(a, Z3Expr(c, a));
      return a;
    }
    Z3_app app = Z3_to_app(c, a);
    Z3_func_decl decl = Z3_get_app_decl(c, app);
    Z3_decl_kind dk = Z3_get_decl_kind(c, decl);
    unsigned nargs = Z3_get_app_num_args(c, app);
    std::vector<Z3_ast> newArgs(nargs);
    bool changed = false;
    for (unsigned i = 0; i < nargs; ++i) {
      Z3_ast orig = Z3_get_app_arg(c, app, i);
      Z3_ast mapped = self(self, orig);
      newArgs[i] = mapped;
      if (mapped != orig)
        changed = true;
    }

    bool isHeavyFP = (dk == Z3_OP_FPA_ADD || dk == Z3_OP_FPA_SUB || dk == Z3_OP_FPA_MUL ||
                      dk == Z3_OP_FPA_DIV || dk == Z3_OP_FPA_FMA || dk == Z3_OP_FPA_SQRT ||
                      dk == Z3_OP_FPA_REM || dk == Z3_OP_FPA_ROUND_TO_INTEGRAL);
    Z3_ast out = a;
    if (isHeavyFP) {
      abstractedAny = true;
      // IEEE-754 add/mul are commutative in value (and fma(rm, a, b, c) in a, b).
      if ((dk == Z3_OP_FPA_ADD || dk == Z3_OP_FPA_MUL) && nargs == 3) {
        if (Z3_get_ast_id(c, newArgs[1]) > Z3_get_ast_id(c, newArgs[2]))
          std::swap(newArgs[1], newArgs[2]);
      } else if (dk == Z3_OP_FPA_FMA && nargs == 4) {
        if (Z3_get_ast_id(c, newArgs[1]) > Z3_get_ast_id(c, newArgs[2]))
          std::swap(newArgs[1], newArgs[2]);
      }
      Z3_func_decl uf = getOrMakeUF(dk, newArgs, Z3_get_sort(c, a));
      out = Z3_mk_app(c, uf, nargs, newArgs.data());
    } else if (changed) {
      out = Z3_update_term(c, a, nargs, newArgs.data());
    }
    auto [ins, _] = memo.emplace(a, Z3Expr(c, out));
    return ins->second.raw();
  };

  return Z3Expr(c, rec(rec, e.raw()));
}

} // namespace veriton
