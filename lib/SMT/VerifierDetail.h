#pragma once

#include "SemanticsDetail.h"
#include "veriton/Verifier.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <algorithm>
#include <array>
#include <bit>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace veriton {
namespace verifier_detail {

inline Z3Expr fpEqual(const Z3Expr &a, const Z3Expr &b) { return a.eq(b); }

inline Z3Expr fpValueRefines(Z3Ctx &ctx, const Elem &src, const Elem &tgt) {
  return fpRefinesWithAnyZero(ctx, src, tgt, src.val.eq(tgt.val), src.val.fpIsZero(),
                              tgt.val.fpIsZero());
}

inline Z3Expr elemValRefines(Z3Ctx &ctx, const Elem &src, const Elem &tgt, mlir::Type ty) {
  if (isFP8E4M3FN(ty))
    return fp8E4M3FNRefines(ctx, src, tgt);
  return mlir::isa<mlir::FloatType>(ty) ? fpValueRefines(ctx, src, tgt) : src.val.eq(tgt.val);
}

inline std::string
formatApproxReason(std::initializer_list<const std::vector<std::string> *> lists) {
  std::string msg = "Approximations used:";
  std::vector<std::string> seen;
  for (const auto *list : lists) {
    for (const auto &tag : *list) {
      if (std::find(seen.begin(), seen.end(), tag) == seen.end()) {
        seen.push_back(tag);
        msg += " " + tag;
      }
    }
  }
  return msg;
}

class ReusableSolver {
public:
  ReusableSolver(Z3Ctx &ctx, unsigned defaultTimeoutMs)
      : solver_(ctx, defaultTimeoutMs), defaultTimeoutMs_(defaultTimeoutMs) {}

  void prepare(const std::vector<Z3Expr> &preconds,
               std::initializer_list<const Z3Expr *> baseGuards, unsigned timeoutMs = 0) {
    if (dirty_)
      solver_.reset();
    solver_.setTimeout(timeoutMs ? timeoutMs : defaultTimeoutMs_);
    for (const auto &p : preconds)
      if (!p.isTrue())
        solver_.add(p);
    for (const Z3Expr *g : baseGuards)
      if (g && !g->isFalse())
        solver_.add(g->lnot());
    dirty_ = true;
  }

  Z3Solver &solver() { return solver_; }

private:
  Z3Solver solver_;
  unsigned defaultTimeoutMs_;
  bool dirty_ = false;
};

inline bool hasDefinedExecAllMemValid(Z3Ctx &ctx, const SharedEnv &shared,
                                      const std::vector<Z3Expr> &preconds, const Z3Expr &ub,
                                      const std::vector<Z3Expr> &extraConds, unsigned timeoutMs,
                                      bool treatUnknownAsTrue, unsigned *checksCounter = nullptr) {
  Z3Sort slotSort = ctx.bvSort(shared.mem.ptrBits - shared.mem.granShift);
  Z3Expr allValid = ctx.constArray(slotSort, ctx.boolVal(true));
  Z3Solver s(ctx, std::min<unsigned>(timeoutMs, 3000));
  for (const auto &p : preconds)
    if (!p.isTrue())
      s.add(p);
  s.add(shared.mem.validRead.eq(allValid));
  s.add(shared.mem.validWrite.eq(allValid));
  if (!ub.isFalse())
    s.add(ub.lnot());
  for (const auto &c : extraConds)
    if (!c.isTrue())
      s.add(c);
  if (checksCounter)
    ++(*checksCounter);
  Z3_lbool r = s.check();
  return treatUnknownAsTrue ? (r != Z3_L_FALSE) : (r == Z3_L_TRUE);
}

inline bool isVacuousUnrollBound(Z3Ctx &ctx, const SharedEnv &shared,
                                 const std::vector<Z3Expr> &preconds, const Z3Expr &ub,
                                 std::initializer_list<const Z3Expr *> hitBounds,
                                 unsigned timeoutMs, unsigned *checksCounter = nullptr) {
  bool anyHit = false, anyAlwaysHit = false;
  std::vector<Z3Expr> nonHitConds;
  for (const Z3Expr *hb : hitBounds) {
    if (!hb || hb->isFalse())
      continue;
    anyHit = true;
    if (hb->isTrue())
      anyAlwaysHit = true;
    else
      nonHitConds.push_back(hb->lnot());
  }
  if (!anyHit || ub.isTrue())
    return false;
  if (!anyAlwaysHit && hasDefinedExecAllMemValid(ctx, shared, preconds, ub, nonHitConds, timeoutMs,
                                                 /*treatUnknownAsTrue=*/false, checksCounter))
    return false;
  return hasDefinedExecAllMemValid(ctx, shared, preconds, ub, {}, timeoutMs,
                                   /*treatUnknownAsTrue=*/true, checksCounter);
}

inline std::optional<SymVal> makeSymbolicArg(Z3Ctx &ctx, unsigned idx, mlir::Type ty,
                                             mlir::DictionaryAttr argAttrs, bool allowPoisonInput,
                                             unsigned ptrBits, bool trackFPRawBits,
                                             std::vector<Z3Expr> &preconds, std::string &errOut) {
  if (auto tdTy = mlir::dyn_cast<mlir::triton::TensorDescType>(ty)) {
    size_t tdNumel = 0;
    if (tdTy.getShape().empty() || !numelFromShapeChecked(tdTy.getShape(), tdNumel)) {
      errOut = "Unsupported tensor descriptor shape (0D, dynamic, or exceeds element limit)";
      return std::nullopt;
    }
    mlir::Type ety = tdTy.getSignlessBlockType().getElementType();
    if (!mlirScalarToZ3Sort(ctx, ety, ptrBits)) {
      errOut = "Unsupported tensor descriptor element type";
      return std::nullopt;
    }
    std::string pfx = "arg" + std::to_string(idx);
    TensorDescVal td;
    Z3Expr baseNp =
        allowPoisonInput ? ctx.constVar(pfx + "_base_np", ctx.boolSort()) : ctx.boolVal(true);
    td.base = Elem{ctx.constVar(pfx + "_base", ctx.bvSort(ptrBits)), baseNp};
    auto bsh = tdTy.getShape();
    td.blockShape.assign(bsh.begin(), bsh.end());
    td.elemType = ety;
    td.shape.reserve(bsh.size());
    td.strides.reserve(bsh.size());
    for (size_t d = 0; d < bsh.size(); ++d) {
      std::string ds = std::to_string(d);
      Z3Expr sNp = allowPoisonInput ? ctx.constVar(pfx + "_sh" + ds + "_np", ctx.boolSort())
                                    : ctx.boolVal(true);
      Z3Expr stNp = allowPoisonInput ? ctx.constVar(pfx + "_st" + ds + "_np", ctx.boolSort())
                                     : ctx.boolVal(true);
      td.shape.push_back(Elem{ctx.constVar(pfx + "_sh" + ds, ctx.bvSort(32)), sNp});
      td.strides.push_back(Elem{ctx.constVar(pfx + "_st" + ds, ctx.bvSort(64)), stNp});
    }
    td.padNaN = ctx.constVar(pfx + "_pad_nan", ctx.boolSort());
    return SymVal{std::move(td)};
  }
  if (!mlir::isa<mlir::IntegerType, mlir::IndexType, mlir::FloatType, mlir::triton::PointerType,
                 mlir::RankedTensorType>(ty)) {
    errOut = "Unsupported function argument type";
    return std::nullopt;
  }
  llvm::SmallVector<int64_t, 4> shape;
  mlir::Type ety = ty;
  size_t numel = 1;
  if (auto st = mlir::dyn_cast<mlir::ShapedType>(ty)) {
    if (!numelFromShapeChecked(st.getShape(), numel)) {
      errOut = "Unsupported tensor shape (dynamic or exceeds element limit)";
      return std::nullopt;
    }
    for (int64_t d : st.getShape())
      shape.push_back(d);
    ety = st.getElementType();
  }
  auto sortOpt = mlirScalarToZ3Sort(ctx, ety, ptrBits);
  if (!sortOpt) {
    errOut = "Unsupported function argument type";
    return std::nullopt;
  }
  bool isCompactPtr = mlir::isa<mlir::triton::PointerType>(ety) && ptrBits < 64;
  unsigned bakedDivBits = 0;
  if (isCompactPtr && argAttrs && numel == 1) {
    auto divVals = parseHintIntVec(argAttrs.get("tt.divisibility"));
    if (divVals.size() == 1 && divVals[0] > 1) {
      uint64_t u = static_cast<uint64_t>(divVals[0]);
      if ((u & (u - 1)) == 0) {
        unsigned tz = static_cast<unsigned>(std::countr_zero(u));
        if (tz < ptrBits - 2)
          bakedDivBits = tz;
      }
    }
  }
  TensorVal tv{shape, ety, {}};
  tv.elems.reserve(numel);
  for (size_t k = 0; k < numel; ++k) {
    std::string nm = (numel == 1) ? ("arg" + std::to_string(idx))
                                  : ("arg" + std::to_string(idx) + "_" + std::to_string(k));
    Z3Expr np = allowPoisonInput ? ctx.constVar(nm + "_np", ctx.boolSort()) : ctx.boolVal(true);
    if (sortOpt->isFP()) {
      if (trackFPRawBits) {
        unsigned bw = mlirScalarBitWidth(ety);
        Z3Expr rawBV = ctx.constVar(nm + "_bits", ctx.bvSort(bw));
        Z3Expr v = ctx.fpFromBV(rawBV, *sortOpt);
        tv.elems.push_back(Elem{v, np, rawBV, std::nullopt});
      } else {
        Z3Expr v = ctx.constVar(nm, *sortOpt);
        tv.elems.push_back(Elem{v, np});
      }
    } else if (isCompactPtr) {
      Z3Expr freeBits = ctx.constVar(nm, ctx.bvSort(ptrBits - 2 - bakedDivBits));
      Z3Expr v = ctx.bvVal(1, 2).concat(freeBits);
      if (bakedDivBits > 0)
        v = v.concat(ctx.bvVal(0, bakedDivBits));
      tv.elems.push_back(Elem{v, np});
    } else {
      Z3Expr v = ctx.constVar(nm, *sortOpt);
      tv.elems.push_back(Elem{v, np});
    }
  }

  collectArgHintConstraints(ctx, tv, argAttrs, /*isTargetUB=*/false,
                            /*skipScalarDiv=*/bakedDivBits > 0, preconds);
  return SymVal{std::move(tv)};
}

inline std::string fmtElem(const Z3Model &m, const Elem &e, bool preserveNaNBits = false) {
  if (m.eval(e.np).isFalse())
    return "poison";
  if (preserveNaNBits && e.rawBits && m.eval(e.val.fpIsNaN()).isTrue())
    return m.eval(*e.rawBits).str();
  return m.eval(e.val).str();
}

inline std::string fmtTV(const Z3Model &m, const TensorVal &tv, bool preserveNaNBits,
                         bool fullTensors = false, size_t defaultLimit = 8) {
  if (tv.numel() == 1)
    return fmtElem(m, tv.elems[0], preserveNaNBits);
  std::string s = "[";
  size_t lim = fullTensors ? tv.numel() : std::min<size_t>(tv.numel(), defaultLimit);
  for (size_t k = 0; k < lim; ++k) {
    if (k)
      s += ", ";
    s += fmtElem(m, tv.elems[k], preserveNaNBits);
  }
  if (tv.numel() > lim)
    s += ", ...";
  return s + "]";
}

inline std::string fmtTD(const Z3Model &m, const TensorDescVal &td) {
  std::string s = "{base=" + fmtElem(m, td.base) + ", shape=[";
  for (size_t d = 0; d < td.shape.size(); ++d) {
    if (d)
      s += ", ";
    s += fmtElem(m, td.shape[d]);
  }
  s += "], strides=[";
  for (size_t d = 0; d < td.strides.size(); ++d) {
    if (d)
      s += ", ";
    s += fmtElem(m, td.strides[d]);
  }
  s += "], pad=";
  s += m.eval(td.padNaN).isTrue() ? "nan}" : "zero}";
  return s;
}

inline std::string fmtBD(const Z3Model &m, const BufferDescVal &bd) {
  return "{base=" + fmtElem(m, bd.base) + ", num_records=" + fmtElem(m, bd.numRecords) + "}";
}

inline std::optional<std::string> fmtSymVal(const Z3Model &m, const SymVal &sv,
                                            bool preserveNaNBits, bool fullTensors = false,
                                            size_t defaultLimit = 8) {
  if (std::holds_alternative<TensorVal>(sv))
    return fmtTV(m, std::get<TensorVal>(sv), preserveNaNBits, fullTensors, defaultLimit);
  if (std::holds_alternative<TensorDescVal>(sv))
    return fmtTD(m, std::get<TensorDescVal>(sv));
  if (std::holds_alternative<BufferDescVal>(sv))
    return fmtBD(m, std::get<BufferDescVal>(sv));
  return std::nullopt;
}

inline void appendUsedGridToModel(const Z3Model &m, const SharedEnv &shared,
                                  const std::array<bool, 3> &usedGrid,
                                  std::map<std::string, std::string> &out) {
  static constexpr const char *kAxes[3] = {"x", "y", "z"};
  for (int i = 0; i < 3; ++i) {
    if (!usedGrid[i])
      continue;
    out[std::string("program_id.") + kAxes[i]] = m.eval(shared.progId[i]).str();
    out[std::string("num_programs.") + kAxes[i]] = m.eval(shared.numProgs[i]).str();
  }
}

inline void appendArgsToModel(const Z3Model &m, const std::vector<SymVal> &symArgs,
                              std::map<std::string, std::string> &out, bool fullTensors = false) {
  for (size_t i = 0; i < symArgs.size(); ++i)
    if (auto s = fmtSymVal(m, symArgs[i], /*preserveNaNBits=*/true, fullTensors))
      out["%arg" + std::to_string(i)] = std::move(*s);
}

inline std::map<std::string, std::string>
extractSingleExecModel(const Z3Model &m, const SharedEnv &shared,
                       const std::array<bool, 3> &usedGrid, const std::vector<SymVal> &symArgs,
                       const std::vector<SymVal> &rets, bool fullTensors = false,
                       bool includeRets = true) {
  std::map<std::string, std::string> out;
  appendUsedGridToModel(m, shared, usedGrid, out);
  appendArgsToModel(m, symArgs, out, fullTensors);
  if (includeRets) {
    for (size_t i = 0; i < rets.size(); ++i)
      if (auto s = fmtSymVal(m, rets[i], /*preserveNaNBits=*/false, fullTensors))
        out["ret_" + std::to_string(i)] = std::move(*s);
  }
  return out;
}

inline std::map<std::string, std::string>
extractCex(Z3Ctx &ctx, const Z3Model &m, const std::vector<SymVal> &symArgs,
           const std::vector<SymVal> &srcRets, const std::vector<SymVal> &tgtRets,
           bool fullTensors = false, bool includeMismatchLane = false,
           const SharedEnv *shared = nullptr, const std::array<bool, 3> *usedGrid = nullptr) {
  std::map<std::string, std::string> cex;
  if (shared && usedGrid)
    appendUsedGridToModel(m, *shared, *usedGrid, cex);
  appendArgsToModel(m, symArgs, cex, fullTensors);
  for (size_t i = 0; i < srcRets.size() && i < tgtRets.size(); ++i) {
    if (srcRets[i].index() != tgtRets[i].index())
      continue;
    auto ss = fmtSymVal(m, srcRets[i], /*preserveNaNBits=*/false, fullTensors);
    auto ts = fmtSymVal(m, tgtRets[i], /*preserveNaNBits=*/false, fullTensors);
    if (!ss || !ts)
      continue;
    cex["src_ret_" + std::to_string(i)] = std::move(*ss);
    cex["tgt_ret_" + std::to_string(i)] = std::move(*ts);
    if (includeMismatchLane && std::holds_alternative<TensorVal>(srcRets[i]) &&
        !cex.count("mismatch_lane")) {
      const auto &sr = std::get<TensorVal>(srcRets[i]);
      const auto &tr = std::get<TensorVal>(tgtRets[i]);
      if (sr.numel() > 1 && sr.numel() == tr.numel()) {
        for (size_t k = 0; k < sr.numel(); ++k) {
          bool sDef = m.eval(sr.elems[k].np).isTrue();
          bool tDef = m.eval(tr.elems[k].np).isTrue();
          bool laneViol =
              sDef &&
              (!tDef ||
               m.eval(elemValRefines(ctx, sr.elems[k], tr.elems[k], sr.elemType)).isFalse());
          if (laneViol) {
            cex["mismatch_lane"] = formatMismatchLane(i, k, sr.shape, fmtElem(m, sr.elems[k]),
                                                      fmtElem(m, tr.elems[k]));
            break;
          }
        }
      }
    }
  }
  return cex;
}

inline std::array<bool, 3> collectUsedGridPreconds(llvm::ArrayRef<mlir::Operation *> funcs,
                                                   SharedEnv &shared,
                                                   std::vector<Z3Expr> &preconds) {
  std::array<bool, 3> axisUsed = {false, false, false};
  llvm::SmallPtrSet<mlir::Operation *, 16> visited;
  std::vector<mlir::Operation *> worklist;
  for (mlir::Operation *fn : funcs) {
    if (fn && visited.insert(fn).second)
      worklist.push_back(fn);
  }
  while (!worklist.empty()) {
    mlir::Operation *fn = worklist.back();
    worklist.pop_back();
    auto mod = fn->getParentOfType<mlir::ModuleOp>();
    fn->walk([&](mlir::Operation *op) {
      if (auto pid = mlir::dyn_cast<mlir::triton::GetProgramIdOp>(op))
        axisUsed[static_cast<unsigned>(pid.getAxis())] = true;
      else if (auto np = mlir::dyn_cast<mlir::triton::GetNumProgramsOp>(op))
        axisUsed[static_cast<unsigned>(np.getAxis())] = true;
      else if (mod) {
        mlir::StringRef calleeName = getDirectCalleeName(op);
        if (!calleeName.empty()) {
          if (auto callee = mod.lookupSymbol<mlir::FunctionOpInterface>(calleeName)) {
            if (!callee.isExternal() && visited.insert(callee.getOperation()).second)
              worklist.push_back(callee.getOperation());
          }
        }
      }
    });
  }
  Z3Ctx &ctx = shared.ctx;
  Z3Expr z = ctx.bvVal(0, 32);
  for (int i = 0; i < 3; ++i) {
    if (!axisUsed[i])
      continue;
    preconds.push_back(shared.numProgs[i].bvsgt(z));
    preconds.push_back(shared.progId[i].bvsge(z).land(shared.progId[i].bvslt(shared.numProgs[i])));
  }
  return axisUsed;
}

} // namespace verifier_detail
} // namespace veriton
