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
  Z3Expr exactEq = src.val.eq(tgt.val);
  if (!src.anyZero && !tgt.anyZero)
    return exactEq;
  Z3Expr srcAZ = elemAnyZero(ctx, src);
  Z3Expr tgtAZ = elemAnyZero(ctx, tgt);
  Z3Expr zeroAnyOk = srcAZ.land(src.val.fpIsZero()).land(tgt.val.fpIsZero());
  Z3Expr tgtExactOk = exactEq.land(tgtAZ.land(tgt.val.fpIsZero()).lnot());
  return zeroAnyOk.lor(tgtExactOk);
}

inline Z3Expr elemValRefines(Z3Ctx &ctx, const Elem &src, const Elem &tgt, mlir::Type ty) {
  if (isFP8E4M3FN(ty))
    return fp8E4M3FNRefines(ctx, src, tgt);
  return mlir::isa<mlir::FloatType>(ty) ? fpValueRefines(ctx, src, tgt) : src.val.eq(tgt.val);
}

inline Z3Expr isDivisibleBy(Z3Ctx &ctx, const Z3Expr &val, uint64_t divK) {
  if (divK <= 1)
    return ctx.boolVal(true);
  unsigned bw = val.bvSize();
  if ((divK & (divK - 1)) == 0) {
    unsigned tz = static_cast<unsigned>(std::countr_zero(divK));
    if (tz >= bw)
      return val.eq(ctx.bvVal(0, bw));
    return val.extract(tz - 1, 0).eq(ctx.bvVal(0, tz));
  }
  if (bw < 64 && divK >= (1ULL << bw))
    return val.eq(ctx.bvVal(0, bw));
  return val.bvurem(ctx.bvVal(divK, bw)).eq(ctx.bvVal(0, bw));
}

inline llvm::SmallVector<int64_t, 4> parseHintDimVec(mlir::Attribute attr) {
  llvm::SmallVector<int64_t, 4> out;
  if (auto ia = mlir::dyn_cast_or_null<mlir::IntegerAttr>(attr)) {
    out.push_back(ia.getInt());
  } else if (auto da = mlir::dyn_cast_or_null<mlir::DenseElementsAttr>(attr)) {
    for (const llvm::APInt &v : da.getValues<llvm::APInt>())
      out.push_back(v.getSExtValue());
  } else if (auto ia32 = mlir::dyn_cast_or_null<mlir::DenseI32ArrayAttr>(attr)) {
    for (int32_t v : ia32.asArrayRef())
      out.push_back(v);
  }
  return out;
}

inline void collectArgHintConstraints(Z3Ctx &ctx, const TensorVal &tv, mlir::DictionaryAttr attrs,
                                      bool isTargetUB, bool skipScalarDiv,
                                      std::vector<Z3Expr> &outConds,
                                      bool *nszSignObsOut = nullptr) {
  if (!attrs || tv.elems.empty())
    return;
  auto contVec = parseHintDimVec(attrs.get("tt.contiguity"));
  auto divVec = parseHintDimVec(attrs.get("tt.divisibility"));
  auto consVec = parseHintDimVec(attrs.get("tt.constancy"));
  if (contVec.empty() && divVec.empty() && consVec.empty())
    return;

  llvm::SmallVector<int64_t, 4> shape = tv.shape;
  if (shape.empty())
    shape.push_back(1);
  size_t rank = shape.size();
  llvm::SmallVector<size_t, 4> strides(rank, 1);
  for (int d = static_cast<int>(rank) - 2; d >= 0; --d)
    strides[d] = strides[d + 1] * static_cast<size_t>(shape[d + 1]);

  bool isIntOrPtr =
      mlir::isa<mlir::IntegerType, mlir::IndexType, mlir::triton::PointerType>(tv.elemType);
  unsigned bw = isIntOrPtr ? tv.elems[0].val.bvSize() : 0;
  unsigned ptrStride = 1;
  if (auto pt = mlir::dyn_cast<mlir::triton::PointerType>(tv.elemType))
    ptrStride = mlirScalarByteWidth(pt.getPointeeType());

  for (size_t d = 0; d < rank; ++d) {
    int64_t cont = (d < contVec.size() && contVec[d] > 0) ? contVec[d] : 1;
    int64_t div = (d < divVec.size()) ? divVec[d] : 1;
    int64_t cons = (d < consVec.size() && consVec[d] > 0) ? consVec[d] : 1;
    int64_t dimSz = shape[d];
    for (size_t f = 0; f < tv.numel(); ++f) {
      int64_t cd = static_cast<int64_t>((f / strides[d]) % static_cast<size_t>(dimSz));
      if (isIntOrPtr && cont > 1 && (cd % cont) != 0) {
        int64_t baseCd = cd - (cd % cont);
        size_t baseF = f - static_cast<size_t>(cd - baseCd) * strides[d];
        uint64_t delta = static_cast<uint64_t>(cd - baseCd) * ptrStride;
        Z3Expr expected = tv.elems[baseF].val.bvadd(ctx.bvVal(delta, bw));
        if (!isTargetUB) {
          outConds.push_back(tv.elems[f].np.eq(tv.elems[baseF].np));
          outConds.push_back(tv.elems[f].val.eq(expected));
        } else {
          outConds.push_back(
              tv.elems[baseF].np.land(tv.elems[f].np).land(tv.elems[f].val.ne(expected)));
        }
      }
      if (isIntOrPtr && div > 1 && (cd % cont) == 0 && !(skipScalarDiv && tv.numel() == 1)) {
        Z3Expr ok = isDivisibleBy(ctx, tv.elems[f].val, static_cast<uint64_t>(div));
        if (!isTargetUB)
          outConds.push_back(ok);
        else
          outConds.push_back(tv.elems[f].np.land(ok.lnot()));
      }
      if (cons > 1 && (cd % cons) != 0) {
        int64_t baseCd = cd - (cd % cons);
        size_t baseF = f - static_cast<size_t>(cd - baseCd) * strides[d];
        if (isTargetUB && nszSignObsOut && mlir::isa<mlir::FloatType>(tv.elemType)) {
          if ((tv.elems[f].anyZero && !tv.elems[f].anyZero->isFalse()) ||
              (tv.elems[baseF].anyZero && !tv.elems[baseF].anyZero->isFalse()))
            *nszSignObsOut = true;
        }
        Z3Expr valEq = isFP8E4M3FN(tv.elemType)
                           ? fp8E4M3FNEqual(ctx, tv.elems[f].val, tv.elems[baseF].val)
                           : (mlir::isa<mlir::FloatType>(tv.elemType)
                                  ? fpEqual(tv.elems[f].val, tv.elems[baseF].val)
                                  : tv.elems[f].val.eq(tv.elems[baseF].val));
        if (!isTargetUB) {
          outConds.push_back(tv.elems[f].np.eq(tv.elems[baseF].np));
          outConds.push_back(valEq);
          if (tv.elems[f].rawBits && tv.elems[baseF].rawBits)
            outConds.push_back(tv.elems[f].rawBits->eq(*tv.elems[baseF].rawBits));
        } else {
          outConds.push_back(tv.elems[baseF].np.land(tv.elems[f].np).land(valEq.lnot()));
        }
      }
    }
  }
}

inline std::optional<SymVal> makeSymbolicArg(Z3Ctx &ctx, unsigned idx, mlir::Type ty,
                                             mlir::DictionaryAttr argAttrs, bool allowPoisonInput,
                                             unsigned ptrBits, bool trackFPRawBits,
                                             std::vector<Z3Expr> &preconds, std::string &errOut) {
  if (auto tdTy = mlir::dyn_cast<mlir::triton::TensorDescType>(ty)) {
    size_t tdNumel = 0;
    if (!numelFromShapeChecked(tdTy.getShape(), tdNumel)) {
      errOut = "Unsupported tensor descriptor shape (dynamic or exceeds element limit)";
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
    if (auto divAttr = argAttrs.getAs<mlir::IntegerAttr>("tt.divisibility")) {
      int64_t divK = divAttr.getInt();
      if (divK > 1) {
        uint64_t u = static_cast<uint64_t>(divK);
        if ((u & (u - 1)) == 0) {
          unsigned tz = static_cast<unsigned>(std::countr_zero(u));
          if (tz < ptrBits - 2)
            bakedDivBits = tz;
        }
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

inline std::map<std::string, std::string>
extractCex(Z3Ctx &ctx, const Z3Model &m, const std::vector<SymVal> &symArgs,
           const std::vector<SymVal> &srcRets, const std::vector<SymVal> &tgtRets,
           bool fullTensors = false, bool includeMismatchLane = false,
           const SharedEnv *shared = nullptr, const std::array<bool, 3> *usedGrid = nullptr) {
  std::map<std::string, std::string> cex;
  if (shared && usedGrid)
    appendUsedGridToModel(m, *shared, *usedGrid, cex);
  for (size_t i = 0; i < symArgs.size(); ++i) {
    if (std::holds_alternative<TensorVal>(symArgs[i]))
      cex["%arg" + std::to_string(i)] =
          fmtTV(m, std::get<TensorVal>(symArgs[i]), true, fullTensors);
    else if (std::holds_alternative<TensorDescVal>(symArgs[i]))
      cex["%arg" + std::to_string(i)] = fmtTD(m, std::get<TensorDescVal>(symArgs[i]));
    else if (std::holds_alternative<BufferDescVal>(symArgs[i]))
      cex["%arg" + std::to_string(i)] = fmtBD(m, std::get<BufferDescVal>(symArgs[i]));
  }
  for (size_t i = 0; i < srcRets.size() && i < tgtRets.size(); ++i) {
    if (std::holds_alternative<TensorDescVal>(srcRets[i]) &&
        std::holds_alternative<TensorDescVal>(tgtRets[i])) {
      cex["src_ret_" + std::to_string(i)] = fmtTD(m, std::get<TensorDescVal>(srcRets[i]));
      cex["tgt_ret_" + std::to_string(i)] = fmtTD(m, std::get<TensorDescVal>(tgtRets[i]));
      continue;
    }
    if (std::holds_alternative<BufferDescVal>(srcRets[i]) &&
        std::holds_alternative<BufferDescVal>(tgtRets[i])) {
      cex["src_ret_" + std::to_string(i)] = fmtBD(m, std::get<BufferDescVal>(srcRets[i]));
      cex["tgt_ret_" + std::to_string(i)] = fmtBD(m, std::get<BufferDescVal>(tgtRets[i]));
      continue;
    }
    if (std::holds_alternative<TensorVal>(srcRets[i]) &&
        std::holds_alternative<TensorVal>(tgtRets[i])) {
      const auto &sr = std::get<TensorVal>(srcRets[i]);
      const auto &tr = std::get<TensorVal>(tgtRets[i]);
      cex["src_ret_" + std::to_string(i)] = fmtTV(m, sr, false, fullTensors);
      cex["tgt_ret_" + std::to_string(i)] = fmtTV(m, tr, false, fullTensors);
      if (includeMismatchLane && sr.numel() > 1 && sr.numel() == tr.numel() &&
          !cex.count("mismatch_lane")) {
        for (size_t k = 0; k < sr.numel(); ++k) {
          bool sDef = m.eval(sr.elems[k].np).isTrue();
          bool tDef = m.eval(tr.elems[k].np).isTrue();
          bool laneViol =
              sDef &&
              (!tDef ||
               m.eval(elemValRefines(ctx, sr.elems[k], tr.elems[k], sr.elemType)).isFalse());
          if (laneViol) {
            std::string sv = fmtElem(m, sr.elems[k]);
            std::string tv = fmtElem(m, tr.elems[k]);
            llvm::SmallVector<int64_t, 4> coords;
            coordsFromFlat(k, sr.shape, coords);
            std::string coordStr = "ret_" + std::to_string(i) + "[";
            for (size_t d = 0; d < coords.size(); ++d) {
              if (d)
                coordStr += ", ";
              coordStr += std::to_string(coords[d]);
            }
            coordStr += "] (src=" + sv + ", tgt=" + tv + ")";
            cex["mismatch_lane"] = std::move(coordStr);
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
        mlir::StringRef calleeName;
        if (auto tc = mlir::dyn_cast<mlir::triton::CallOp>(op))
          calleeName = tc.getCallee();
        else if (auto fc = mlir::dyn_cast<mlir::func::CallOp>(op))
          calleeName = fc.getCallee();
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
