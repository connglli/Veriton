#include "SemanticsDetail.h"

#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;

namespace veriton {

std::optional<bool> execTritonMemOp(Operation &op, ExecContext &ec) {
  Z3Ctx &ctx = ec.ctx();

  return llvm::TypeSwitch<Operation *, std::optional<bool>>(&op)
      .Case<triton::LoadOp>([&](auto o) {
        const auto &ptrT = std::get<TensorVal>(ec.env[o.getPtr()]);
        const TensorVal *maskT = o.getMask() ? &std::get<TensorVal>(ec.env[o.getMask()]) : nullptr;
        const TensorVal *otherT = o.getOther() ? &std::get<TensorVal>(ec.env[o.getOther()]) : nullptr;
        Type rty = o.getType();
        Type ety = getElemType(rty);
        unsigned nbytes = mlirScalarByteWidth(ety);
        TensorVal out{getShapeVec(rty), ety, {}};
        out.elems.reserve(ptrT.numel());
        for (size_t i = 0; i < ptrT.numel(); ++i) {
          const Elem &ep = ptrT.elems[i];
          Z3Expr m = ctx.boolVal(true);
          if (maskT) {
            const Elem &em = maskT->elems[i];
            ec.st.addUB(ec.pathCond.land(em.np.lnot()));
            m = em.val.eq(ctx.bvVal(1, 1));
          }
          Z3Expr active = ec.pathCond.land(m);
          ec.st.addUB(active.land(ep.np.lnot()));
          Elem loaded = o.getIsVolatile()
                            ? ec.st.loadVolatileBytes(ep.val, nbytes, ety, active)
                            : ec.st.loadBytes(ep.val, nbytes, ety, active);
          if (maskT) {
            Elem fb = otherT ? otherT->elems[i]
                             : Elem{defaultScalarVal(ctx, ety, ec.st.mem.ptrBits()), ctx.boolVal(false)};
            out.elems.push_back(iteElem(ctx, m, loaded, fb));
          } else {
            out.elems.push_back(loaded);
          }
        }
        ec.setRes(op, 0, std::move(out));
        return true;
      })
      .Case<triton::StoreOp>([&](auto o) {
        const auto &ptrT = std::get<TensorVal>(ec.env[o.getPtr()]);
        const auto &valT = std::get<TensorVal>(ec.env[o.getValue()]);
        const TensorVal *maskT = o.getMask() ? &std::get<TensorVal>(ec.env[o.getMask()]) : nullptr;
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
      })
      .Case<triton::AtomicStoreOp>([&](auto o) {
        const auto &ptrT = std::get<TensorVal>(ec.env[o.getPtr()]);
        const auto &valT = std::get<TensorVal>(ec.env[o.getValue()]);
        const TensorVal *maskT = o.getMask() ? &std::get<TensorVal>(ec.env[o.getMask()]) : nullptr;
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
      })
      .Case<triton::AtomicRMWOp>([&](auto o) {
        const auto &ptrT = std::get<TensorVal>(ec.env[o.getPtr()]);
        const auto &valT = std::get<TensorVal>(ec.env[o.getVal()]);
        const TensorVal *maskT = o.getMask() ? &std::get<TensorVal>(ec.env[o.getMask()]) : nullptr;
        Type ety = valT.elemType;
        unsigned nbytes = mlirScalarByteWidth(ety);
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
          switch (o.getAtomicRmwOp()) {
          case triton::RMWOp::ADD: nv = old.val.bvadd(ev.val); break;
          case triton::RMWOp::FADD: nv = ctx.fpAdd(ctx.rne(), old.val, ev.val); break;
          case triton::RMWOp::AND: nv = old.val.bvand(ev.val); break;
          case triton::RMWOp::OR: nv = old.val.bvor(ev.val); break;
          case triton::RMWOp::XOR: nv = old.val.bvxor(ev.val); break;
          case triton::RMWOp::XCHG: nv = ev.val; break;
          case triton::RMWOp::MAX: nv = ctx.ite(old.val.bvsgt(ev.val), old.val, ev.val); break;
          case triton::RMWOp::MIN: nv = ctx.ite(old.val.bvslt(ev.val), old.val, ev.val); break;
          case triton::RMWOp::UMAX: nv = ctx.ite(old.val.bvugt(ev.val), old.val, ev.val); break;
          case triton::RMWOp::UMIN: nv = ctx.ite(old.val.bvult(ev.val), old.val, ev.val); break;
          }
          Z3Expr newNp = (o.getAtomicRmwOp() == triton::RMWOp::XCHG) ? ev.np : old.np.land(ev.np);
          std::optional<Z3Expr> newRB = (o.getAtomicRmwOp() == triton::RMWOp::XCHG) ? ev.rawBits : std::nullopt;
          ec.st.storeBytes(ep.val, Elem{nv, newNp, newRB, std::nullopt}, ety, active);
          out.elems.push_back(
              maskT ? iteElem(ctx, m, old, Elem{defaultScalarVal(ctx, ety, ec.st.mem.ptrBits()), ctx.boolVal(false)})
                    : old);
        }
        ec.setRes(op, 0, std::move(out));
        return true;
      })
      .Case<triton::AtomicLoadOp>([&](auto o) {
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
            out.elems.push_back(iteElem(ctx, m, loaded, Elem{defaultScalarVal(ctx, ety, ec.st.mem.ptrBits()), ctx.boolVal(false)}));
          else
            out.elems.push_back(loaded);
        }
        ec.setRes(op, 0, std::move(out));
        return true;
      })
      .Case<triton::AtomicCASOp>([&](auto o) {
        const auto &ptrT = std::get<TensorVal>(ec.env[o.getPtr()]);
        const auto &cmpT = std::get<TensorVal>(ec.env[o.getCmp()]);
        const auto &valT = std::get<TensorVal>(ec.env[o.getVal()]);
        Type ety = valT.elemType;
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
          Z3Expr doSwap = elemToBV(ctx, old).eq(elemToBV(ctx, ecmp));
          ec.st.storeBytes(ep.val, ev, ety, ec.pathCond.land(doSwap));
          out.elems.push_back(old);
        }
        ec.setRes(op, 0, std::move(out));
        return true;
      })
      .Case<triton::MakeTensorDescOp>([&](auto o) {
        auto descTy = o.getType();
        TensorDescVal td;
        td.base = std::get<TensorVal>(ec.env[o.getBase()]).elems[0];
        for (Value v : o.getShape())
          td.shape.push_back(std::get<TensorVal>(ec.env[v]).elems[0]);
        for (Value v : o.getStrides())
          td.strides.push_back(std::get<TensorVal>(ec.env[v]).elems[0]);
        auto bsh = descTy.getShape();
        td.blockShape.assign(bsh.begin(), bsh.end());
        td.elemType = descTy.getSignlessBlockType().getElementType();
        td.padNaN = ctx.boolVal(o.getPadding() == triton::PaddingOption::PAD_NAN);
        ec.setRes(op, 0, std::move(td));
        return true;
      })
      .Case<triton::DescriptorLoadOp>([&](auto o) {
        const auto &td = std::get<TensorDescVal>(ec.env[o.getDesc()]);
        Type rty = o.getType();
        auto bsh = getShapeVec(rty);
        Type ety = getElemType(rty);
        unsigned nbytes = mlirScalarByteWidth(ety);
        unsigned ptrBits = ec.st.mem.ptrBits();
        size_t rank = bsh.size();
        size_t numel = numelFromShape(bsh);

        std::vector<Elem> idxElems;
        idxElems.reserve(rank);
        for (Value iv : o.getIndices())
          idxElems.push_back(std::get<TensorVal>(ec.env[iv]).elems[0]);

        Z3Expr zero64 = ctx.bvVal(0, 64);
        Z3Expr elemBytes64 = ctx.bvVal(nbytes, 64);
        Z3Expr metaOk = ctx.boolVal(true);
        Z3Expr strideOk = td.base.np;
        std::vector<Z3Expr> idx64, shape64;
        idx64.reserve(rank);
        shape64.reserve(rank);
        for (size_t d = 0; d < rank; ++d) {
          metaOk = metaOk.land(idxElems[d].np).land(td.shape[d].np);
          strideOk = strideOk.land(td.strides[d].np);
          Z3Expr iv = idxElems[d].val;
          idx64.push_back((iv.bvSize() < 64) ? iv.sext(64 - iv.bvSize()) : iv);
          Z3Expr sv = td.shape[d].val;
          shape64.push_back((sv.bvSize() < 64) ? sv.zext(64 - sv.bvSize()) : sv);
        }
        ec.st.addUB(ec.pathCond.land(metaOk.lnot()));

        Elem zeroElem{defaultScalarVal(ctx, ety, ptrBits), ctx.boolVal(true)};
        Elem padElem = zeroElem;
        if (auto ft = dyn_cast<FloatType>(ety); ft && !td.padNaN.isFalse()) {
          llvm::APFloat nanF = llvm::APFloat::getNaN(ft.getFloatSemantics());
          std::optional<Z3Expr> nanRB;
          if (ec.st.shared().mem.trackFPRawBits)
            nanRB = apIntToBV(ctx, nanF.bitcastToAPInt());
          Elem nanElem{apFloatToFP(ctx, nanF, ety), ctx.boolVal(true), nanRB, std::nullopt};
          padElem = td.padNaN.isTrue() ? nanElem : iteElem(ctx, td.padNaN, nanElem, zeroElem);
        }

        TensorVal out{bsh, ety, {}};
        out.elems.reserve(numel);
        llvm::SmallVector<int64_t, 4> coords;
        for (size_t f = 0; f < numel; ++f) {
          coordsFromFlat(f, bsh, coords);
          Z3Expr inBounds = ctx.boolVal(true);
          Z3Expr totalOff64 = zero64;
          for (size_t d = 0; d < rank; ++d) {
            Z3Expr off = idx64[d].bvadd(ctx.bvVal(static_cast<uint64_t>(coords[d]), 64));
            inBounds = inBounds.land(off.bvsge(zero64)).land(off.bvslt(shape64[d]));
            totalOff64 = totalOff64.bvadd(off.bvmul(td.strides[d].val));
          }
          Z3Expr byteOff = totalOff64.bvmul(elemBytes64);
          if (ptrBits < 64)
            byteOff = byteOff.extract(ptrBits - 1, 0);
          Z3Expr active = ec.pathCond.land(inBounds);
          ec.st.addUB(active.land(strideOk.lnot()));
          Elem loaded = ec.st.loadBytes(td.base.val.bvadd(byteOff), nbytes, ety, active);
          out.elems.push_back(iteElem(ctx, inBounds, loaded, padElem));
        }
        ec.setRes(op, 0, std::move(out));
        return true;
      })
      .Case<triton::DescriptorStoreOp>([&](auto o) {
        const auto &td = std::get<TensorDescVal>(ec.env[o.getDesc()]);
        const auto &valT = std::get<TensorVal>(ec.env[o.getSrc()]);
        auto bsh = valT.shape;
        Type ety = valT.elemType;
        unsigned nbytes = mlirScalarByteWidth(ety);
        unsigned ptrBits = ec.st.mem.ptrBits();
        size_t rank = bsh.size();
        size_t numel = valT.numel();

        std::vector<Elem> idxElems;
        idxElems.reserve(rank);
        for (Value iv : o.getIndices())
          idxElems.push_back(std::get<TensorVal>(ec.env[iv]).elems[0]);

        Z3Expr zero64 = ctx.bvVal(0, 64);
        Z3Expr elemBytes64 = ctx.bvVal(nbytes, 64);
        Z3Expr metaOk = ctx.boolVal(true);
        Z3Expr strideOk = td.base.np;
        std::vector<Z3Expr> idx64, shape64;
        idx64.reserve(rank);
        shape64.reserve(rank);
        for (size_t d = 0; d < rank; ++d) {
          metaOk = metaOk.land(idxElems[d].np).land(td.shape[d].np);
          strideOk = strideOk.land(td.strides[d].np);
          Z3Expr iv = idxElems[d].val;
          idx64.push_back((iv.bvSize() < 64) ? iv.sext(64 - iv.bvSize()) : iv);
          Z3Expr sv = td.shape[d].val;
          shape64.push_back((sv.bvSize() < 64) ? sv.zext(64 - sv.bvSize()) : sv);
        }
        ec.st.addUB(ec.pathCond.land(metaOk.lnot()));

        llvm::SmallVector<int64_t, 4> coords;
        for (size_t f = 0; f < numel; ++f) {
          coordsFromFlat(f, bsh, coords);
          Z3Expr inBounds = ctx.boolVal(true);
          Z3Expr totalOff64 = zero64;
          for (size_t d = 0; d < rank; ++d) {
            Z3Expr off = idx64[d].bvadd(ctx.bvVal(static_cast<uint64_t>(coords[d]), 64));
            inBounds = inBounds.land(off.bvsge(zero64)).land(off.bvslt(shape64[d]));
            totalOff64 = totalOff64.bvadd(off.bvmul(td.strides[d].val));
          }
          Z3Expr byteOff = totalOff64.bvmul(elemBytes64);
          if (ptrBits < 64)
            byteOff = byteOff.extract(ptrBits - 1, 0);
          Z3Expr active = ec.pathCond.land(inBounds);
          ec.st.addUB(active.land(strideOk.lnot()));
          ec.st.storeBytes(td.base.val.bvadd(byteOff), valT.elems[f], ety, active);
        }
        return true;
      })
      .Case<triton::DescriptorGatherOp>([&](auto o) -> bool {
        const auto &td = std::get<TensorDescVal>(ec.env[o.getDesc()]);
        const auto &xOffT = std::get<TensorVal>(ec.env[o.getXOffsets()]);
        const Elem &yOffE = std::get<TensorVal>(ec.env[o.getYOffset()]).elems[0];
        Type rty = o.getType();
        auto bsh = getShapeVec(rty);
        if (bsh.size() != 2 || td.shape.size() != 2) {
          ec.st.errorMsg = "tt.descriptor_gather requires 2D descriptor";
          return false;
        }
        Type ety = getElemType(rty);
        unsigned nbytes = mlirScalarByteWidth(ety);
        unsigned ptrBits = ec.st.mem.ptrBits();
        Z3Expr zero64 = ctx.bvVal(0, 64);
        Z3Expr elemBytes64 = ctx.bvVal(nbytes, 64);
        Z3Expr shape0 = td.shape[0].val.zext(64 - td.shape[0].val.bvSize());
        Z3Expr shape1 = td.shape[1].val.zext(64 - td.shape[1].val.bvSize());
        Z3Expr y64 = (yOffE.val.bvSize() < 64) ? yOffE.val.sext(64 - yOffE.val.bvSize()) : yOffE.val;
        ec.st.addUB(ec.pathCond.land(
            yOffE.np.land(td.shape[0].np).land(td.shape[1].np).lnot()));
        Z3Expr strideOk = td.base.np.land(td.strides[0].np).land(td.strides[1].np);

        Elem zeroElem{defaultScalarVal(ctx, ety, ptrBits), ctx.boolVal(true)};
        Elem padElem = zeroElem;
        if (auto ft = dyn_cast<FloatType>(ety); ft && !td.padNaN.isFalse()) {
          llvm::APFloat nanF = llvm::APFloat::getNaN(ft.getFloatSemantics());
          std::optional<Z3Expr> nanRB;
          if (ec.st.shared().mem.trackFPRawBits)
            nanRB = apIntToBV(ctx, nanF.bitcastToAPInt());
          Elem nanElem{apFloatToFP(ctx, nanF, ety), ctx.boolVal(true), nanRB, std::nullopt};
          padElem = td.padNaN.isTrue() ? nanElem : iteElem(ctx, td.padNaN, nanElem, zeroElem);
        }

        TensorVal out{bsh, ety, {}};
        out.elems.reserve(static_cast<size_t>(bsh[0] * bsh[1]));
        for (int64_t r = 0; r < bsh[0]; ++r) {
          const Elem &xe = xOffT.elems[static_cast<size_t>(r)];
          ec.st.addUB(ec.pathCond.land(xe.np.lnot()));
          Z3Expr off0 = (xe.val.bvSize() < 64) ? xe.val.sext(64 - xe.val.bvSize()) : xe.val;
          Z3Expr rowOk = off0.bvsge(zero64).land(off0.bvslt(shape0));
          Z3Expr rowTerm = off0.bvmul(td.strides[0].val);
          for (int64_t c = 0; c < bsh[1]; ++c) {
            Z3Expr off1 = y64.bvadd(ctx.bvVal(static_cast<uint64_t>(c), 64));
            Z3Expr inBounds = rowOk.land(off1.bvsge(zero64)).land(off1.bvslt(shape1));
            Z3Expr byteOff = rowTerm.bvadd(off1.bvmul(td.strides[1].val)).bvmul(elemBytes64);
            if (ptrBits < 64)
              byteOff = byteOff.extract(ptrBits - 1, 0);
            Z3Expr active = ec.pathCond.land(inBounds);
            ec.st.addUB(active.land(strideOk.lnot()));
            Elem loaded = ec.st.loadBytes(td.base.val.bvadd(byteOff), nbytes, ety, active);
            out.elems.push_back(iteElem(ctx, inBounds, loaded, padElem));
          }
        }
        ec.setRes(op, 0, std::move(out));
        return true;
      })
      .Case<triton::DescriptorScatterOp>([&](auto o) -> bool {
        const auto &td = std::get<TensorDescVal>(ec.env[o.getDesc()]);
        const auto &xOffT = std::get<TensorVal>(ec.env[o.getXOffsets()]);
        const Elem &yOffE = std::get<TensorVal>(ec.env[o.getYOffset()]).elems[0];
        const auto &valT = std::get<TensorVal>(ec.env[o.getSrc()]);
        auto bsh = valT.shape;
        if (bsh.size() != 2 || td.shape.size() != 2) {
          ec.st.errorMsg = "tt.descriptor_scatter requires 2D descriptor";
          return false;
        }
        Type ety = valT.elemType;
        unsigned nbytes = mlirScalarByteWidth(ety);
        unsigned ptrBits = ec.st.mem.ptrBits();
        Z3Expr zero64 = ctx.bvVal(0, 64);
        Z3Expr elemBytes64 = ctx.bvVal(nbytes, 64);
        Z3Expr shape0 = td.shape[0].val.zext(64 - td.shape[0].val.bvSize());
        Z3Expr shape1 = td.shape[1].val.zext(64 - td.shape[1].val.bvSize());
        Z3Expr y64 = (yOffE.val.bvSize() < 64) ? yOffE.val.sext(64 - yOffE.val.bvSize()) : yOffE.val;
        ec.st.addUB(ec.pathCond.land(
            yOffE.np.land(td.shape[0].np).land(td.shape[1].np).lnot()));
        Z3Expr strideOk = td.base.np.land(td.strides[0].np).land(td.strides[1].np);

        for (int64_t r = 0; r < bsh[0]; ++r) {
          const Elem &xe = xOffT.elems[static_cast<size_t>(r)];
          ec.st.addUB(ec.pathCond.land(xe.np.lnot()));
          Z3Expr off0 = (xe.val.bvSize() < 64) ? xe.val.sext(64 - xe.val.bvSize()) : xe.val;
          Z3Expr rowOk = off0.bvsge(zero64).land(off0.bvslt(shape0));
          Z3Expr rowTerm = off0.bvmul(td.strides[0].val);
          for (int64_t c = 0; c < bsh[1]; ++c) {
            Z3Expr off1 = y64.bvadd(ctx.bvVal(static_cast<uint64_t>(c), 64));
            Z3Expr inBounds = rowOk.land(off1.bvsge(zero64)).land(off1.bvslt(shape1));
            Z3Expr byteOff = rowTerm.bvadd(off1.bvmul(td.strides[1].val)).bvmul(elemBytes64);
            if (ptrBits < 64)
              byteOff = byteOff.extract(ptrBits - 1, 0);
            Z3Expr active = ec.pathCond.land(inBounds);
            ec.st.addUB(active.land(strideOk.lnot()));
            ec.st.storeBytes(td.base.val.bvadd(byteOff),
                             valT.elems[static_cast<size_t>(r * bsh[1] + c)], ety, active);
          }
        }
        return true;
      })
      .Case<triton::AssertOp>([&](auto o) {
        const auto &ct = std::get<TensorVal>(ec.env[o.getCondition()]);
        for (const auto &e : ct.elems)
          ec.st.addUB(ec.pathCond.land(e.np.lnot().lor(e.val.eq(ctx.bvVal(0, 1)))));
        return true;
      })
      .Case<LLVM::AssumeOp>([&](auto o) {
        const auto &ct = std::get<TensorVal>(ec.env[o.getCond()]);
        for (const auto &e : ct.elems)
          ec.st.addUB(ec.pathCond.land(e.np.lnot().lor(e.val.eq(ctx.bvVal(0, 1)))));
        return true;
      })
      .Case<triton::amdgpu::MakeBufferDescOp>([&](auto o) {
        const auto &baseT = std::get<TensorVal>(ec.env[o.getBase()]);
        const auto &nrT = std::get<TensorVal>(ec.env[o.getNumRecords()]);
        auto ptrTy = cast<triton::PointerType>(o.getBase().getType());
        ec.setRes(op, 0, BufferDescVal{baseT.elems[0], nrT.elems[0], ptrTy.getPointeeType()});
        return true;
      })
      .Case<triton::amdgpu::BufferLoadOp>([&](auto o) {
        const SymVal &baseSym = ec.env[o.getPtr()];
        Elem basePtr{ctx.bvVal(0, 64), ctx.boolVal(true)};
        Elem numRec{ctx.bvVal(static_cast<uint64_t>(triton::amdgpu::kDefaultBufferSizeBytes), 32),
                    ctx.boolVal(true)};
        if (std::holds_alternative<BufferDescVal>(baseSym)) {
          const auto &bd = std::get<BufferDescVal>(baseSym);
          basePtr = bd.base;
          numRec = bd.numRecords;
        } else {
          basePtr = std::get<TensorVal>(baseSym).elems[0];
        }
        const auto &offT = std::get<TensorVal>(ec.env[o.getOffsets()]);
        const TensorVal *maskT = o.getMask() ? &std::get<TensorVal>(ec.env[o.getMask()]) : nullptr;
        const TensorVal *otherT = o.getOther() ? &std::get<TensorVal>(ec.env[o.getOther()]) : nullptr;
        const TensorVal *soffT = o.getSoffset() ? &std::get<TensorVal>(ec.env[o.getSoffset()]) : nullptr;

        Type rty = o.getType();
        Type ety = getElemType(rty);
        unsigned nbytes = mlirScalarByteWidth(ety);
        Z3Expr elemBytes32 = ctx.bvVal(nbytes, 32);
        Z3Expr elemBytes64 = ctx.bvVal(nbytes, 64);
        Z3Expr numRec64 = numRec.val.zext(32);

        TensorVal out{getShapeVec(rty), ety, {}};
        out.elems.reserve(offT.numel());
        for (size_t i = 0; i < offT.numel(); ++i) {
          Z3Expr m = ctx.boolVal(true);
          if (maskT) {
            ec.st.addUB(ec.pathCond.land(maskT->elems[i].np.lnot()));
            m = maskT->elems[i].val.eq(ctx.bvVal(1, 1));
          }
          Z3Expr active = ec.pathCond.land(m);
          const Elem &eo = offT.elems[i];
          Z3Expr offNp = eo.np;
          Z3Expr vOffBytes32 = eo.val.bvmul(elemBytes32);
          Z3Expr sOffBytes32 = ctx.bvVal(0, 32);
          if (soffT) {
            const Elem &es = (soffT->numel() == 1) ? soffT->elems[0] : soffT->elems[i];
            offNp = offNp.land(es.np);
            Z3Expr sv = es.val;
            if (sv.bvSize() > 32) sv = sv.extract(31, 0);
            else if (sv.bvSize() < 32) sv = sv.sext(32 - sv.bvSize());
            sOffBytes32 = sv.bvmul(elemBytes32);
          }
          ec.st.addUB(active.land(basePtr.np.lnot().lor(numRec.np.lnot()).lor(offNp.lnot())));
          Z3Expr totalOff64 = vOffBytes32.zext(32).bvadd(sOffBytes32.zext(32));
          Z3Expr inBounds = totalOff64.bvadd(elemBytes64).bvule(numRec64);
          Elem loaded = ec.st.loadBytes(basePtr.val.bvadd(totalOff64), nbytes, ety, active.land(inBounds));
          Elem zeroVal{defaultScalarVal(ctx, ety), ctx.boolVal(true)};
          Elem resActive = iteElem(ctx, inBounds, loaded, zeroVal);
          if (maskT) {
            Elem fb = otherT ? otherT->elems[i] : zeroVal;
            out.elems.push_back(iteElem(ctx, m, resActive, fb));
          } else {
            out.elems.push_back(resActive);
          }
        }
        ec.setRes(op, 0, std::move(out));
        return true;
      })
      .Case<triton::amdgpu::BufferStoreOp>([&](auto o) {
        const SymVal &baseSym = ec.env[o.getPtr()];
        Elem basePtr{ctx.bvVal(0, 64), ctx.boolVal(true)};
        Elem numRec{ctx.bvVal(static_cast<uint64_t>(triton::amdgpu::kDefaultBufferSizeBytes), 32),
                    ctx.boolVal(true)};
        if (std::holds_alternative<BufferDescVal>(baseSym)) {
          const auto &bd = std::get<BufferDescVal>(baseSym);
          basePtr = bd.base;
          numRec = bd.numRecords;
        } else {
          basePtr = std::get<TensorVal>(baseSym).elems[0];
        }
        const auto &valT = std::get<TensorVal>(ec.env[o.getValue()]);
        const auto &offT = std::get<TensorVal>(ec.env[o.getOffsets()]);
        const TensorVal *maskT = o.getMask() ? &std::get<TensorVal>(ec.env[o.getMask()]) : nullptr;
        const TensorVal *soffT = o.getSoffset() ? &std::get<TensorVal>(ec.env[o.getSoffset()]) : nullptr;

        unsigned nbytes = mlirScalarByteWidth(valT.elemType);
        Z3Expr elemBytes32 = ctx.bvVal(nbytes, 32);
        Z3Expr elemBytes64 = ctx.bvVal(nbytes, 64);
        Z3Expr numRec64 = numRec.val.zext(32);

        for (size_t i = 0; i < offT.numel(); ++i) {
          Z3Expr m = ctx.boolVal(true);
          if (maskT) {
            ec.st.addUB(ec.pathCond.land(maskT->elems[i].np.lnot()));
            m = maskT->elems[i].val.eq(ctx.bvVal(1, 1));
          }
          Z3Expr active = ec.pathCond.land(m);
          const Elem &eo = offT.elems[i];
          Z3Expr offNp = eo.np;
          Z3Expr vOffBytes32 = eo.val.bvmul(elemBytes32);
          Z3Expr sOffBytes32 = ctx.bvVal(0, 32);
          if (soffT) {
            const Elem &es = (soffT->numel() == 1) ? soffT->elems[0] : soffT->elems[i];
            offNp = offNp.land(es.np);
            Z3Expr sv = es.val;
            if (sv.bvSize() > 32) sv = sv.extract(31, 0);
            else if (sv.bvSize() < 32) sv = sv.sext(32 - sv.bvSize());
            sOffBytes32 = sv.bvmul(elemBytes32);
          }
          ec.st.addUB(active.land(basePtr.np.lnot().lor(numRec.np.lnot()).lor(offNp.lnot())));
          Z3Expr totalOff64 = vOffBytes32.zext(32).bvadd(sOffBytes32.zext(32));
          Z3Expr inBounds = totalOff64.bvadd(elemBytes64).bvule(numRec64);
          ec.st.storeBytes(basePtr.val.bvadd(totalOff64), valT.elems[i], valT.elemType, active.land(inBounds));
        }
        return true;
      })
      .Default([](Operation *) -> std::optional<bool> { return std::nullopt; });
}

} // namespace veriton
