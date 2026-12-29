#include "../OpRegistry.h"

#include "triton/Dialect/Triton/IR/Dialect.h"

using namespace mlir;

namespace veriton {

template <> struct OpSMT<triton::LoadOp> {
  static bool toSMT(triton::LoadOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &ptrT = std::get<TensorVal>(ec.env[o.getPtr()]);
    const TensorVal *maskT = o.getMask() ? &std::get<TensorVal>(ec.env[o.getMask()]) : nullptr;
    const TensorVal *otherT = o.getOther() ? &std::get<TensorVal>(ec.env[o.getOther()]) : nullptr;
    Type rty = o.getType();
    Type ety = getElemType(rty);
    unsigned nbytes = mlirScalarByteWidth(ety);
    TensorVal out{getShapeVec(rty), ety, {}};
    out.elems.reserve(ptrT.numel());
    bool useCSE = !o.getIsVolatile() && ptrT.numel() > 1;
    std::unordered_map<ElemTripleKey, Elem, ElemTripleKeyHash> loadCache;
    Elem dummyKey{ctx.boolVal(true), ctx.boolVal(true)};
    Elem defFb{defaultScalarVal(ctx, ety, ec.st.mem.ptrBits()), ctx.boolVal(false)};
    for (size_t i = 0; i < ptrT.numel(); ++i) {
      const Elem &ep = ptrT.elems[i];
      const Elem &em = maskT ? maskT->elems[i] : dummyKey;
      const Elem &eo = (maskT && otherT) ? otherT->elems[i] : defFb;
      if (useCSE) {
        ElemTripleKey key{makeElemKey(ep), makeElemKey(em), makeElemKey(eo)};
        if (auto it = loadCache.find(key); it != loadCache.end()) {
          out.elems.push_back(it->second);
          continue;
        }
      }
      Z3Expr m = ctx.boolVal(true);
      if (maskT) {
        ec.st.addUB(ec.pathCond.land(em.np.lnot()));
        m = em.val.eq(ctx.bvVal(1, 1));
      }
      Z3Expr active = ec.pathCond.land(m);
      ec.st.addUB(active.land(ep.np.lnot()));
      Elem loaded = o.getIsVolatile() ? ec.st.loadVolatileBytes(ep.val, nbytes, ety, active)
                                      : ec.st.loadBytes(ep.val, nbytes, ety, active);
      Elem res = maskT ? iteElem(ctx, m, loaded, eo) : loaded;
      if (useCSE)
        loadCache.emplace(ElemTripleKey{makeElemKey(ep), makeElemKey(em), makeElemKey(eo)}, res);
      out.elems.push_back(std::move(res));
    }
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

static bool maskedStoreToSMT(Value ptrV, Value valV, Value maskV, ExecContext &ec) {
  Z3Ctx &ctx = ec.ctx();
  const auto &ptrT = std::get<TensorVal>(ec.env[ptrV]);
  const auto &valT = std::get<TensorVal>(ec.env[valV]);
  const TensorVal *maskT = maskV ? &std::get<TensorVal>(ec.env[maskV]) : nullptr;
  for (size_t i = 0; i < ptrT.numel(); ++i) {
    const Elem &ep = ptrT.elems[i];
    Z3Expr m = ctx.boolVal(true);
    if (maskT) {
      ec.st.addUB(ec.pathCond.land(maskT->elems[i].np.lnot()));
      m = maskT->elems[i].val.eq(ctx.bvVal(1, 1));
    }
    Z3Expr active = ec.pathCond.land(m);
    ec.st.addUB(active.land(ep.np.lnot()));
    ec.st.storeBytes(ep.val, valT.elems[i], valT.elemType, active);
  }
  return true;
}

template <> struct OpSMT<triton::StoreOp> {
  static bool toSMT(triton::StoreOp o, ExecContext &ec) {
    return maskedStoreToSMT(o.getPtr(), o.getValue(), o.getMask(), ec);
  }
};

template <> struct OpSMT<triton::AtomicStoreOp> {
  static bool toSMT(triton::AtomicStoreOp o, ExecContext &ec) {
    return maskedStoreToSMT(o.getPtr(), o.getValue(), o.getMask(), ec);
  }
};

template <> struct OpSMT<triton::AtomicRMWOp> {
  static bool toSMT(triton::AtomicRMWOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &ptrT = std::get<TensorVal>(ec.env[o.getPtr()]);
    const auto &valT = std::get<TensorVal>(ec.env[o.getVal()]);
    const TensorVal *maskT = o.getMask() ? &std::get<TensorVal>(ec.env[o.getMask()]) : nullptr;
    Type ety = valT.elemType;
    if (getElemType(o.getType()) != ety || getShapeVec(o.getType()) != valT.shape ||
        ptrT.numel() != valT.numel() || (maskT && maskT->numel() != ptrT.numel())) {
      ec.st.errorMsg = "Unsupported tt.atomic_rmw operand/result type mismatch";
      return false;
    }
    bool isFP = isa<FloatType>(ety);
    bool isE4 = isFP8E4M3FN(ety);
    auto rmwOp = o.getAtomicRmwOp();
    if (rmwOp == triton::RMWOp::FADD && !isFP) {
      ec.st.errorMsg = "Unsupported tt.atomic_rmw fadd on non-float type";
      return false;
    }
    if (isFP && (rmwOp == triton::RMWOp::ADD || rmwOp == triton::RMWOp::AND ||
                 rmwOp == triton::RMWOp::OR || rmwOp == triton::RMWOp::XOR ||
                 rmwOp == triton::RMWOp::UMAX || rmwOp == triton::RMWOp::UMIN)) {
      ec.st.errorMsg = "Unsupported integer tt.atomic_rmw op on float type";
      return false;
    }
    unsigned nbytes = mlirScalarByteWidth(ety);
    Z3Sort f32 = ctx.fpSort(8, 24);
    auto fpMinMax = [&](const Z3Expr &a, const Z3Expr &b, bool isMin) -> Z3Expr {
      Z3Expr fa = isE4 ? fp8E4M3FNToF16(ctx, a) : a;
      Z3Expr fb = isE4 ? fp8E4M3FNToF16(ctx, b) : b;
      Z3Sort s = fa.sort();
      Z3Expr bothZ = fa.fpIsZero().land(fb.fpIsZero());
      Z3Expr zeroRes =
          isMin
              ? ctx.ite(fa.fpIsNeg().lor(fb.fpIsNeg()), ctx.fpZero(s, true), ctx.fpZero(s, false))
              : ctx.ite(fa.fpIsPos().lor(fb.fpIsPos()), ctx.fpZero(s, false), ctx.fpZero(s, true));
      Z3Expr cmp = isMin ? fa.fpLt(fb) : fa.fpGt(fb);
      Z3Expr ord = ctx.ite(bothZ, zeroRes, ctx.ite(cmp, fa, fb));
      Z3Expr res = ctx.ite(fa.fpIsNaN(), fb, ctx.ite(fb.fpIsNaN(), fa, ord));
      return isE4 ? fpToFP8E4M3FN(ctx, ctx.rne(), res) : res;
    };
    TensorVal out{valT.shape, ety, {}};
    for (size_t i = 0; i < ptrT.numel(); ++i) {
      const Elem &ep = ptrT.elems[i];
      const Elem &ev = valT.elems[i];
      Z3Expr m = ctx.boolVal(true);
      if (maskT) {
        ec.st.addUB(ec.pathCond.land(maskT->elems[i].np.lnot()));
        m = maskT->elems[i].val.eq(ctx.bvVal(1, 1));
      }
      Z3Expr active = ec.pathCond.land(m);
      ec.st.addUB(active.land(ep.np.lnot()));
      Elem old = ec.st.loadBytes(ep.val, nbytes, ety, active);
      Z3Expr nv = old.val;
      switch (rmwOp) {
      case triton::RMWOp::ADD:
        nv = old.val.bvadd(ev.val);
        break;
      case triton::RMWOp::FADD:
        if (isE4) {
          nv = fpToFP8E4M3FN(ctx, ctx.rne(),
                             ctx.fpAdd(ctx.rne(), fp8E4M3FNToSort(ctx, ctx.rne(), old.val, f32),
                                       fp8E4M3FNToSort(ctx, ctx.rne(), ev.val, f32)));
        } else {
          nv = ctx.fpAdd(ctx.rne(), old.val, ev.val);
        }
        break;
      case triton::RMWOp::AND:
        nv = old.val.bvand(ev.val);
        break;
      case triton::RMWOp::OR:
        nv = old.val.bvor(ev.val);
        break;
      case triton::RMWOp::XOR:
        nv = old.val.bvxor(ev.val);
        break;
      case triton::RMWOp::XCHG:
        nv = ev.val;
        break;
      case triton::RMWOp::MAX:
        nv = isFP ? fpMinMax(old.val, ev.val, false)
                  : ctx.ite(old.val.bvsgt(ev.val), old.val, ev.val);
        break;
      case triton::RMWOp::MIN:
        nv = isFP ? fpMinMax(old.val, ev.val, true)
                  : ctx.ite(old.val.bvslt(ev.val), old.val, ev.val);
        break;
      case triton::RMWOp::UMAX:
        nv = ctx.ite(old.val.bvugt(ev.val), old.val, ev.val);
        break;
      case triton::RMWOp::UMIN:
        nv = ctx.ite(old.val.bvult(ev.val), old.val, ev.val);
        break;
      }
      Z3Expr newNp = (rmwOp == triton::RMWOp::XCHG) ? ev.np : old.np.land(ev.np);
      if (isFP && rmwOp != triton::RMWOp::XCHG &&
          ((old.anyZero && !old.anyZero->isFalse()) || (ev.anyZero && !ev.anyZero->isFalse())))
        ec.st.addApprox("fastmath_nsz_sign_observable");
      std::optional<Z3Expr> newRB = (rmwOp == triton::RMWOp::XCHG) ? ev.rawBits : std::nullopt;
      std::optional<Z3Expr> newAZ = (rmwOp == triton::RMWOp::XCHG) ? ev.anyZero : std::nullopt;
      ec.st.storeBytes(ep.val, Elem{nv, newNp, newRB, newAZ}, ety, active);
      out.elems.push_back(
          maskT ? iteElem(ctx, m, old,
                          Elem{defaultScalarVal(ctx, ety, ec.st.mem.ptrBits()), ctx.boolVal(false)})
                : old);
    }
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::AtomicLoadOp> {
  static bool toSMT(triton::AtomicLoadOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &ptrT = std::get<TensorVal>(ec.env[o.getPtr()]);
    const TensorVal *maskT = o.getMask() ? &std::get<TensorVal>(ec.env[o.getMask()]) : nullptr;
    Type rty = o.getType();
    Type ety = getElemType(rty);
    unsigned nbytes = mlirScalarByteWidth(ety);
    TensorVal out{getShapeVec(rty), ety, {}};
    out.elems.reserve(ptrT.numel());
    for (size_t i = 0; i < ptrT.numel(); ++i) {
      const Elem &ep = ptrT.elems[i];
      Z3Expr m = ctx.boolVal(true);
      if (maskT) {
        ec.st.addUB(ec.pathCond.land(maskT->elems[i].np.lnot()));
        m = maskT->elems[i].val.eq(ctx.bvVal(1, 1));
      }
      Z3Expr active = ec.pathCond.land(m);
      ec.st.addUB(active.land(ep.np.lnot()));
      Elem loaded = ec.st.loadBytes(ep.val, nbytes, ety, active);
      if (maskT)
        out.elems.push_back(
            iteElem(ctx, m, loaded,
                    Elem{defaultScalarVal(ctx, ety, ec.st.mem.ptrBits()), ctx.boolVal(false)}));
      else
        out.elems.push_back(loaded);
    }
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::AtomicCASOp> {
  static bool toSMT(triton::AtomicCASOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &ptrT = std::get<TensorVal>(ec.env[o.getPtr()]);
    const auto &cmpT = std::get<TensorVal>(ec.env[o.getCmp()]);
    const auto &valT = std::get<TensorVal>(ec.env[o.getVal()]);
    Type ety = valT.elemType;
    if (getElemType(o.getType()) != ety || getShapeVec(o.getType()) != valT.shape ||
        cmpT.elemType != ety || cmpT.shape != valT.shape || ptrT.numel() != valT.numel()) {
      ec.st.errorMsg = "Unsupported tt.atomic_cas operand/result type mismatch";
      return false;
    }
    unsigned nbytes = mlirScalarByteWidth(ety);
    TensorVal out{valT.shape, ety, {}};
    out.elems.reserve(ptrT.numel());
    for (size_t i = 0; i < ptrT.numel(); ++i) {
      const Elem &ep = ptrT.elems[i];
      const Elem &ecmp = cmpT.elems[i];
      const Elem &ev = valT.elems[i];
      ec.st.addUB(ec.pathCond.land(ep.np.lnot().lor(ecmp.np.lnot())));
      Elem old = ec.st.loadBytes(ep.val, nbytes, ety, ec.pathCond);
      ec.st.addUB(ec.pathCond.land(old.np.lnot()));
      if (isa<FloatType>(ety) &&
          ((old.anyZero && !old.anyZero->isFalse()) || (ecmp.anyZero && !ecmp.anyZero->isFalse())))
        ec.st.addApprox("fastmath_nsz_sign_observable");
      Z3Expr doSwap = elemToBV(ctx, old).eq(elemToBV(ctx, ecmp));
      // Per Triton's AtomicCASOp spec, non-matching lanes write back `old`, so
      // write permission is checked unconditionally on active lanes.
      ec.st.storeBytes(ep.val, iteElem(ctx, doSwap, ev, old), ety, ec.pathCond);
      out.elems.push_back(old);
    }
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

void registerTritonMemSMTOps(SMTOpRegistry &reg) {
  reg.add<triton::LoadOp>();
  reg.add<triton::StoreOp>();
  reg.add<triton::AtomicStoreOp>();
  reg.add<triton::AtomicRMWOp>();
  reg.add<triton::AtomicLoadOp>();
  reg.add<triton::AtomicCASOp>();
}

} // namespace veriton
