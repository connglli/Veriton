#include "EvalDetail.h"

#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/TypeSwitch.h"

#include <cmath>

using namespace mlir;

namespace veriton {

std::optional<bool> execEvalTritonOp(Operation &op, EvalContext &ec) {
  if (op.getName().getStringRef() == "tt.cat") {
    const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
    const auto &b = std::get<CTensor>(ec.env[op.getOperand(1)]);
    CTensor out{getShapeVec(op.getResult(0).getType()), a.elemTy, a.elems};
    out.elems.insert(out.elems.end(), b.elems.begin(), b.elems.end());
    ec.setR(op, 0, std::move(out));
    return true;
  }

  return llvm::TypeSwitch<Operation *, std::optional<bool>>(&op)
      .Case<triton::MulhiUIOp>([&](auto) {
        return ec.runIntBin(op, [](uint64_t x, uint64_t y, unsigned bw) {
          llvm::APInt p = llvm::APInt(bw, x).zext(2 * bw) * llvm::APInt(bw, y).zext(2 * bw);
          return CElem{false, p.extractBits(bw, bw).getZExtValue()};
        });
      })
      .Case<triton::PreciseDivFOp>([&](auto) {
        return ec.runFPBin(op, arith::FastMathFlags::none,
                           [](llvm::APFloat a, const llvm::APFloat &b) {
                             a.divide(b, llvm::APFloat::rmNearestTiesToEven);
                             return a;
                           });
      })
      .Case<triton::PreciseSqrtOp>([&](auto) {
        const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
        Type dstEt = getElemType(op.getResult(0).getType());
        CTensor out{a.shape, dstEt, {}};
        for (const auto &e : a.elems) {
          if (e.poison) { out.elems.push_back({true, 0}); continue; }
          llvm::APFloat orig = toAPF(e.bits, a.elemTy);
          llvm::APFloat fr(0.0);
          if (isa<Float32Type>(dstEt) && isa<Float32Type>(a.elemTy)) {
            fr = llvm::APFloat(std::sqrt(orig.convertToFloat()));
          } else {
            llvm::APFloat fa = orig;
            bool loses = false;
            fa.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven, &loses);
            fr = llvm::APFloat(std::sqrt(fa.convertToDouble()));
            fr.convert(fpSem(dstEt), llvm::APFloat::rmNearestTiesToEven, &loses);
          }
          out.elems.push_back({false, fromAPFCanon(fr)});
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::BitcastOp, triton::IntToPtrOp, triton::PtrToIntOp>([&](Operation *) {
        const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
        Type rty = op.getResult(0).getType(), dstEt = getElemType(rty);
        unsigned dbw = mlirScalarBitWidth(dstEt);
        CTensor out{getShapeVec(rty), dstEt, {}};
        for (const auto &e : a.elems)
          out.elems.push_back(e.poison ? CElem{true, 0} : CElem{false, maskU(e.bits, dbw)});
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::FpToFpOp>([&](auto o) {
        const auto &a = std::get<CTensor>(ec.env[o.getSrc()]);
        Type dstEt = getElemType(o.getType());
        auto rm = (o.getRounding() && *o.getRounding() == triton::RoundingMode::RTZ)
                      ? llvm::APFloat::rmTowardZero
                      : llvm::APFloat::rmNearestTiesToEven;
        CTensor out{a.shape, dstEt, {}};
        for (const auto &e : a.elems) {
          if (e.poison) { out.elems.push_back({true, 0}); continue; }
          llvm::APFloat f = toAPF(e.bits, a.elemTy);
          bool loses = false;
          f.convert(fpSem(dstEt), rm, &loses);
          out.elems.push_back({false, fromAPFCanon(f)});
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::ClampFOp>([&](auto o) {
        const auto &xt = std::get<CTensor>(ec.env[o.getX()]);
        const auto &lot = std::get<CTensor>(ec.env[o.getMin()]);
        const auto &hit = std::get<CTensor>(ec.env[o.getMax()]);
        bool propNan = (o.getPropagateNan() == triton::PropagateNan::ALL);
        CTensor out{xt.shape, xt.elemTy, {}};
        for (size_t i = 0; i < xt.elems.size(); ++i) {
          if (xt.elems[i].poison || lot.elems[i].poison || hit.elems[i].poison) {
            out.elems.push_back({true, 0});
            continue;
          }
          llvm::APFloat x = toAPF(xt.elems[i].bits, xt.elemTy);
          llvm::APFloat lo = toAPF(lot.elems[i].bits, xt.elemTy);
          llvm::APFloat hi = toAPF(hit.elems[i].bits, xt.elemTy);
          llvm::APFloat res = propNan ? llvm::minimum(llvm::maximum(x, lo), hi)
                                      : llvm::minnum(llvm::maxnum(x, lo), hi);
          out.elems.push_back({false, fromAPFCanon(res)});
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::AddPtrOp>([&](auto o) {
        const auto &pt = std::get<CTensor>(ec.env[o.getPtr()]);
        const auto &ot = std::get<CTensor>(ec.env[o.getOffset()]);
        unsigned eb = mlirScalarByteWidth(cast<triton::PointerType>(pt.elemTy).getPointeeType());
        unsigned obw = mlirScalarBitWidth(ot.elemTy);
        CTensor out{pt.shape, pt.elemTy, {}};
        for (size_t i = 0; i < pt.elems.size(); ++i) {
          if (pt.elems[i].poison || ot.elems[i].poison) { out.elems.push_back({true, 0}); continue; }
          uint64_t addr = pt.elems[i].bits + static_cast<uint64_t>(toS(ot.elems[i].bits, obw)) * eb;
          out.elems.push_back({false, addr});
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::MakeRangeOp>([&](auto o) {
        Type rty = o.getType(), ety = getElemType(rty);
        unsigned bw = mlirScalarBitWidth(ety);
        CTensor out{getShapeVec(rty), ety, {}};
        for (int64_t k = static_cast<int32_t>(o.getStart()); k < static_cast<int32_t>(o.getEnd()); ++k)
          out.elems.push_back({false, maskU(static_cast<uint64_t>(k), bw)});
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::SplatOp>([&](auto o) {
        const auto &a = std::get<CTensor>(ec.env[o.getSrc()]);
        auto sh = getShapeVec(o.getType());
        ec.setR(op, 0, CTensor{sh, a.elemTy, std::vector<CElem>(numelFromShape(sh), a.elems[0])});
        return true;
      })
      .Case<triton::UnsplatOp>([&](auto o) {
        const auto &a = std::get<CTensor>(ec.env[o.getSrc()]);
        ec.setR(op, 0, CTensor{{}, a.elemTy, {a.elems[0]}});
        return true;
      })
      .Case<triton::ExpandDimsOp>([&](auto o) {
        const auto &a = std::get<CTensor>(ec.env[o.getSrc()]);
        ec.setR(op, 0, CTensor{getShapeVec(o.getType()), a.elemTy, a.elems});
        return true;
      })
      .Case<triton::BroadcastOp>([&](auto o) {
        const auto &a = std::get<CTensor>(ec.env[o.getSrc()]);
        auto dsh = getShapeVec(o.getType());
        CTensor out{dsh, a.elemTy, {}};
        llvm::SmallVector<int64_t, 4> dc, sc(a.shape.size());
        for (size_t df = 0; df < numelFromShape(dsh); ++df) {
          coordsFromFlat(df, dsh, dc);
          for (size_t d = 0; d < a.shape.size(); ++d)
            sc[d] = (a.shape[d] == 1) ? 0 : dc[d];
          out.elems.push_back(a.elems[flatFromCoords(sc, a.shape)]);
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::ReshapeOp>([&](auto o) {
        const auto &a = std::get<CTensor>(ec.env[o.getSrc()]);
        ec.setR(op, 0, CTensor{getShapeVec(o.getType()), a.elemTy, a.elems});
        return true;
      })
      .Case<triton::TransOp>([&](auto o) {
        const auto &a = std::get<CTensor>(ec.env[o.getSrc()]);
        auto ord = o.getOrder();
        auto dsh = getShapeVec(o.getType());
        CTensor out{dsh, a.elemTy, {}};
        llvm::SmallVector<int64_t, 4> dc, sc(ord.size());
        for (size_t df = 0; df < numelFromShape(dsh); ++df) {
          coordsFromFlat(df, dsh, dc);
          for (size_t od = 0; od < ord.size(); ++od)
            sc[ord[od]] = dc[od];
          out.elems.push_back(a.elems[flatFromCoords(sc, a.shape)]);
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::JoinOp>([&](auto o) {
        const auto &a = std::get<CTensor>(ec.env[o.getLhs()]);
        const auto &b = std::get<CTensor>(ec.env[o.getRhs()]);
        CTensor out{getShapeVec(o.getType()), a.elemTy, {}};
        for (size_t i = 0; i < a.elems.size(); ++i) {
          out.elems.push_back(a.elems[i]);
          out.elems.push_back(b.elems[i]);
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::SplitOp>([&](auto o) {
        const auto &a = std::get<CTensor>(ec.env[o.getSrc()]);
        CTensor r0{getShapeVec(o.getOutLHS().getType()), a.elemTy, {}};
        CTensor r1{getShapeVec(o.getOutRHS().getType()), a.elemTy, {}};
        for (size_t i = 0; i < a.elems.size() / 2; ++i) {
          r0.elems.push_back(a.elems[2 * i]);
          r1.elems.push_back(a.elems[2 * i + 1]);
        }
        ec.setR(op, 0, std::move(r0));
        ec.setR(op, 1, std::move(r1));
        return true;
      })
      .Case<triton::DotOp>([&](auto o) -> bool {
        const auto &a = std::get<CTensor>(ec.env[o.getA()]);
        const auto &b = std::get<CTensor>(ec.env[o.getB()]);
        const auto &c = std::get<CTensor>(ec.env[o.getC()]);
        int64_t batch = 1, M = 0, K = 0, N = 0;
        if (a.shape.size() == 2) { M = a.shape[0]; K = a.shape[1]; N = b.shape[1]; }
        else if (a.shape.size() == 3) { batch = a.shape[0]; M = a.shape[1]; K = a.shape[2]; N = b.shape[2]; }
        else { ec.st.err = "Unsupported tt.dot rank"; return false; }
        bool isFP = isa<FloatType>(c.elemTy);
        unsigned abw = mlirScalarBitWidth(a.elemTy), bbw = mlirScalarBitWidth(b.elemTy), cbw = mlirScalarBitWidth(c.elemTy);
        CTensor out{getShapeVec(o.getType()), c.elemTy, {}};
        for (int64_t bi = 0; bi < batch; ++bi)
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
                  acc = {false, fromAPFCanon(fc)};
                } else {
                  acc = {false, maskU(acc.bits + static_cast<uint64_t>(toS(ea.bits, abw) * toS(eb.bits, bbw)), cbw)};
                }
              }
              out.elems.push_back(acc);
            }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::ReduceOp>([&](auto o) -> bool {
        int32_t ax = o.getAxis();
        size_t nIn = o.getSrcs().size();
        std::vector<const CTensor *> srcs;
        for (Value v : o.getSrcs()) srcs.push_back(&std::get<CTensor>(ec.env[v]));
        auto ssh = srcs[0]->shape;
        int64_t axLen = ssh[ax];
        llvm::SmallVector<int64_t, 4> osh;
        for (size_t d = 0; d < ssh.size(); ++d)
          if (static_cast<int32_t>(d) != ax) osh.push_back(ssh[d]);
        Block &comb = o.getCombineOp().front();
        std::vector<std::vector<CElem>> outL(nIn);
        llvm::SmallVector<int64_t, 4> oc, sc;
        for (size_t of = 0; of < numelFromShape(osh); ++of) {
          coordsFromFlat(of, osh, oc);
          sc = oc; sc.insert(sc.begin() + ax, 0);
          size_t f0 = flatFromCoords(sc, ssh);
          std::vector<CVal> accs;
          for (size_t r = 0; r < nIn; ++r) accs.push_back(CTensor{{}, srcs[r]->elemTy, {srcs[r]->elems[f0]}});
          for (int64_t k = 1; k < axLen; ++k) {
            sc[ax] = k;
            size_t fk = flatFromCoords(sc, ssh);
            auto sub = ec.env;
            for (size_t r = 0; r < nIn; ++r) {
              sub[comb.getArgument(r)] = accs[r];
              sub[comb.getArgument(nIn + r)] = CTensor{{}, srcs[r]->elemTy, {srcs[r]->elems[fk]}};
            }
            std::vector<CVal> nxt;
            if (!ec.execBlock(comb, sub, nxt, nullptr)) return false;
            if (ec.st.ub || ec.st.boundHit) return true;
            accs = std::move(nxt);
          }
          for (size_t r = 0; r < nIn; ++r) outL[r].push_back(std::get<CTensor>(accs[r]).elems[0]);
        }
        for (size_t r = 0; r < nIn; ++r) {
          Type rty = op.getResult(r).getType();
          ec.setR(op, r, CTensor{getShapeVec(rty), getElemType(rty), std::move(outL[r])});
        }
        return true;
      })
      .Case<triton::GatherOp>([&](auto o) {
        const auto &src = std::get<CTensor>(ec.env[o.getSrc()]);
        const auto &idx = std::get<CTensor>(ec.env[o.getIndices()]);
        int32_t ax = o.getAxis();
        auto dsh = getShapeVec(o.getType());
        int64_t axLen = src.shape[ax];
        unsigned ibw = mlirScalarBitWidth(idx.elemTy);
        CTensor out{dsh, src.elemTy, {}};
        llvm::SmallVector<int64_t, 4> dc;
        for (size_t df = 0; df < numelFromShape(dsh); ++df) {
          coordsFromFlat(df, dsh, dc);
          if (idx.elems[df].poison) { out.elems.push_back({true, 0}); continue; }
          int64_t k = toS(idx.elems[df].bits, ibw);
          if (k < 0 || k >= axLen) { out.elems.push_back({true, 0}); continue; }
          dc[ax] = k;
          out.elems.push_back(src.elems[flatFromCoords(dc, src.shape)]);
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::HistogramOp>([&](auto o) {
        const auto &src = std::get<CTensor>(ec.env[o.getSrc()]);
        const CTensor *mask = o.getMask() ? &std::get<CTensor>(ec.env[o.getMask()]) : nullptr;
        auto dsh = getShapeVec(o.getType());
        Type ety = getElemType(o.getType());
        unsigned bw = mlirScalarBitWidth(ety), sbw = mlirScalarBitWidth(src.elemTy);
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
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::ScanOp>([&](auto o) -> bool {
        int32_t ax = o.getAxis();
        bool rev = o.getReverse();
        size_t nIn = o.getSrcs().size();
        std::vector<const CTensor *> srcs;
        for (Value v : o.getSrcs()) srcs.push_back(&std::get<CTensor>(ec.env[v]));
        auto ssh = srcs[0]->shape;
        int64_t axLen = ssh[ax];
        llvm::SmallVector<int64_t, 4> osh;
        for (size_t d = 0; d < ssh.size(); ++d)
          if (static_cast<int32_t>(d) != ax) osh.push_back(ssh[d]);
        Block &comb = o.getCombineOp().front();
        std::vector<std::vector<CElem>> outL(nIn, std::vector<CElem>(srcs[0]->elems.size()));
        llvm::SmallVector<int64_t, 4> oc, sc;
        for (size_t of = 0; of < numelFromShape(osh); ++of) {
          coordsFromFlat(of, osh, oc);
          sc = oc; sc.insert(sc.begin() + ax, 0);
          std::vector<CVal> accs;
          for (int64_t step = 0; step < axLen; ++step) {
            sc[ax] = rev ? (axLen - 1 - step) : step;
            size_t fk = flatFromCoords(sc, ssh);
            std::vector<CVal> cur;
            for (size_t r = 0; r < nIn; ++r) cur.push_back(CTensor{{}, srcs[r]->elemTy, {srcs[r]->elems[fk]}});
            if (step == 0) {
              accs = std::move(cur);
            } else {
              auto sub = ec.env;
              for (size_t r = 0; r < nIn; ++r) {
                sub[comb.getArgument(r)] = accs[r];
                sub[comb.getArgument(nIn + r)] = cur[r];
              }
              std::vector<CVal> nxt;
              if (!ec.execBlock(comb, sub, nxt, nullptr)) return false;
              if (ec.st.ub || ec.st.boundHit) return true;
              accs = std::move(nxt);
            }
            for (size_t r = 0; r < nIn; ++r) outL[r][fk] = std::get<CTensor>(accs[r]).elems[0];
          }
        }
        for (size_t r = 0; r < nIn; ++r) {
          Type rty = op.getResult(r).getType();
          ec.setR(op, r, CTensor{getShapeVec(rty), getElemType(rty), std::move(outL[r])});
        }
        return true;
      })
      .Case<triton::LoadOp>([&](auto o) {
        const auto &pt = std::get<CTensor>(ec.env[o.getPtr()]);
        const CTensor *mt = o.getMask() ? &std::get<CTensor>(ec.env[o.getMask()]) : nullptr;
        const CTensor *ot = o.getOther() ? &std::get<CTensor>(ec.env[o.getOther()]) : nullptr;
        Type rty = o.getType(), ety = getElemType(rty);
        unsigned nb = mlirScalarByteWidth(ety);
        CTensor out{getShapeVec(rty), ety, {}};
        for (size_t i = 0; i < pt.elems.size(); ++i) {
          bool m = true;
          if (mt) {
            if (mt->elems[i].poison) { ec.st.setUB("load poison mask"); return true; }
            m = (mt->elems[i].bits & 1) != 0;
          }
          if (m) {
            if (pt.elems[i].poison) { ec.st.setUB("load poison ptr"); return true; }
            out.elems.push_back(o.getIsVolatile()
                                    ? ec.st.loadVolatileBytes(pt.elems[i].bits, nb, ety)
                                    : ec.st.loadBytes(pt.elems[i].bits, nb, ety));
          } else {
            out.elems.push_back(ot ? ot->elems[i] : CElem{true, 0});
          }
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::StoreOp, triton::AtomicStoreOp>([&](Operation *) {
        Value ptrV = isa<triton::StoreOp>(op) ? cast<triton::StoreOp>(op).getPtr()
                                              : cast<triton::AtomicStoreOp>(op).getPtr();
        Value valV = isa<triton::StoreOp>(op) ? cast<triton::StoreOp>(op).getValue()
                                              : cast<triton::AtomicStoreOp>(op).getValue();
        Value maskV = isa<triton::StoreOp>(op) ? cast<triton::StoreOp>(op).getMask()
                                               : cast<triton::AtomicStoreOp>(op).getMask();
        const auto &pt = std::get<CTensor>(ec.env[ptrV]);
        const auto &vt = std::get<CTensor>(ec.env[valV]);
        const CTensor *mt = maskV ? &std::get<CTensor>(ec.env[maskV]) : nullptr;
        for (size_t i = 0; i < pt.elems.size(); ++i) {
          bool m = true;
          if (mt) {
            if (mt->elems[i].poison) { ec.st.setUB("store poison mask"); return true; }
            m = (mt->elems[i].bits & 1) != 0;
          }
          if (m) {
            if (pt.elems[i].poison) { ec.st.setUB("store poison ptr"); return true; }
            ec.st.storeBytes(pt.elems[i].bits, vt.elems[i], vt.elemTy);
          }
        }
        return true;
      })
      .Case<triton::AtomicRMWOp>([&](auto o) {
        const auto &pt = std::get<CTensor>(ec.env[o.getPtr()]);
        const auto &vt = std::get<CTensor>(ec.env[o.getVal()]);
        const CTensor *mt = o.getMask() ? &std::get<CTensor>(ec.env[o.getMask()]) : nullptr;
        unsigned nb = mlirScalarByteWidth(vt.elemTy), bw = mlirScalarBitWidth(vt.elemTy);
        CTensor out{vt.shape, vt.elemTy, {}};
        for (size_t i = 0; i < pt.elems.size(); ++i) {
          bool m = true;
          if (mt) {
            if (mt->elems[i].poison) { ec.st.setUB("atomic_rmw poison mask"); return true; }
            m = (mt->elems[i].bits & 1) != 0;
          }
          if (m) {
            if (pt.elems[i].poison) { ec.st.setUB("atomic_rmw poison ptr"); return true; }
            CElem old = ec.st.loadBytes(pt.elems[i].bits, nb, vt.elemTy);
            CElem ev = vt.elems[i];
            CElem nv{(o.getAtomicRmwOp() == triton::RMWOp::XCHG) ? ev.poison : (old.poison || ev.poison), 0};
            if (!nv.poison) {
              switch (o.getAtomicRmwOp()) {
              case triton::RMWOp::ADD: nv.bits = maskU(old.bits + ev.bits, bw); break;
              case triton::RMWOp::FADD: { auto f = toAPF(old.bits, vt.elemTy); f.add(toAPF(ev.bits, vt.elemTy), llvm::APFloat::rmNearestTiesToEven); nv.bits = fromAPFCanon(f); break; }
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
            ec.st.storeBytes(pt.elems[i].bits, nv, vt.elemTy);
            out.elems.push_back(old);
          } else {
            out.elems.push_back({true, 0});
          }
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::AtomicLoadOp>([&](auto o) {
        const auto &pt = std::get<CTensor>(ec.env[o.getPtr()]);
        const CTensor *mt = o.getMask() ? &std::get<CTensor>(ec.env[o.getMask()]) : nullptr;
        Type rty = o.getType(), ety = getElemType(rty);
        unsigned nb = mlirScalarByteWidth(ety);
        CTensor out{getShapeVec(rty), ety, {}};
        for (size_t i = 0; i < pt.elems.size(); ++i) {
          bool m = true;
          if (mt) {
            if (mt->elems[i].poison) { ec.st.setUB("atomic_load poison mask"); return true; }
            m = (mt->elems[i].bits & 1) != 0;
          }
          if (m) {
            if (pt.elems[i].poison) { ec.st.setUB("atomic_load poison ptr"); return true; }
            out.elems.push_back(ec.st.loadBytes(pt.elems[i].bits, nb, ety));
          } else {
            out.elems.push_back({true, 0});
          }
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::AtomicCASOp>([&](auto o) {
        const auto &pt = std::get<CTensor>(ec.env[o.getPtr()]);
        const auto &ct = std::get<CTensor>(ec.env[o.getCmp()]);
        const auto &vt = std::get<CTensor>(ec.env[o.getVal()]);
        unsigned nb = mlirScalarByteWidth(vt.elemTy), bw = mlirScalarBitWidth(vt.elemTy);
        CTensor out{vt.shape, vt.elemTy, {}};
        for (size_t i = 0; i < pt.elems.size(); ++i) {
          if (pt.elems[i].poison || ct.elems[i].poison) { ec.st.setUB("atomic_cas poison ptr/cmp"); return true; }
          CElem old = ec.st.loadBytes(pt.elems[i].bits, nb, vt.elemTy);
          if (old.poison) { ec.st.setUB("atomic_cas poison mem"); return true; }
          if (maskU(old.bits, bw) == maskU(ct.elems[i].bits, bw))
            ec.st.storeBytes(pt.elems[i].bits, vt.elems[i], vt.elemTy);
          out.elems.push_back(old);
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::MakeTensorDescOp>([&](auto o) {
        auto descTy = o.getType();
        CTensorDesc td;
        td.base = std::get<CTensor>(ec.env[o.getBase()]).elems[0];
        for (Value v : o.getShape())
          td.shape.push_back(std::get<CTensor>(ec.env[v]).elems[0]);
        for (Value v : o.getStrides())
          td.strides.push_back(std::get<CTensor>(ec.env[v]).elems[0]);
        auto bsh = descTy.getShape();
        td.blockShape.assign(bsh.begin(), bsh.end());
        td.elemTy = descTy.getSignlessBlockType().getElementType();
        td.padNaN = (o.getPadding() == triton::PaddingOption::PAD_NAN);
        ec.setR(op, 0, std::move(td));
        return true;
      })
      .Case<triton::DescriptorLoadOp>([&](auto o) {
        const auto &td = std::get<CTensorDesc>(ec.env[o.getDesc()]);
        Type rty = o.getType();
        auto bsh = getShapeVec(rty);
        Type ety = getElemType(rty);
        unsigned nb = mlirScalarByteWidth(ety);
        size_t rank = bsh.size(), n = numelFromShape(bsh);
        std::vector<int64_t> idx64(rank), shape64(rank);
        for (size_t d = 0; d < rank; ++d) {
          CElem ie = std::get<CTensor>(ec.env[o.getIndices()[d]]).elems[0];
          if (ie.poison || td.shape[d].poison) {
            ec.st.setUB("descriptor_load poison index/shape");
            return true;
          }
          idx64[d] = toS(ie.bits, 32);
          shape64[d] = static_cast<int64_t>(maskU(td.shape[d].bits, 32));
        }
        CElem padElem{false, 0};
        if (td.padNaN && isa<FloatType>(ety))
          padElem = CElem{false, fromAPF(llvm::APFloat::getNaN(fpSem(ety)))};
        CTensor out{bsh, ety, {}};
        out.elems.reserve(n);
        llvm::SmallVector<int64_t, 4> coords;
        for (size_t f = 0; f < n; ++f) {
          coordsFromFlat(f, bsh, coords);
          bool inB = true;
          uint64_t tot = 0;
          bool strideBad = td.base.poison;
          for (size_t d = 0; d < rank; ++d) {
            int64_t off = idx64[d] + coords[d];
            if (off < 0 || off >= shape64[d]) inB = false;
            if (td.strides[d].poison) strideBad = true;
            tot += static_cast<uint64_t>(off) * td.strides[d].bits;
          }
          if (!inB) {
            out.elems.push_back(padElem);
            continue;
          }
          if (strideBad) {
            ec.st.setUB("descriptor_load poison base/stride");
            return true;
          }
          out.elems.push_back(ec.st.loadBytes(td.base.bits + tot * nb, nb, ety));
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::DescriptorStoreOp>([&](auto o) {
        const auto &td = std::get<CTensorDesc>(ec.env[o.getDesc()]);
        const auto &vt = std::get<CTensor>(ec.env[o.getSrc()]);
        auto bsh = vt.shape;
        unsigned nb = mlirScalarByteWidth(vt.elemTy);
        size_t rank = bsh.size(), n = vt.elems.size();
        std::vector<int64_t> idx64(rank), shape64(rank);
        for (size_t d = 0; d < rank; ++d) {
          CElem ie = std::get<CTensor>(ec.env[o.getIndices()[d]]).elems[0];
          if (ie.poison || td.shape[d].poison) {
            ec.st.setUB("descriptor_store poison index/shape");
            return true;
          }
          idx64[d] = toS(ie.bits, 32);
          shape64[d] = static_cast<int64_t>(maskU(td.shape[d].bits, 32));
        }
        llvm::SmallVector<int64_t, 4> coords;
        for (size_t f = 0; f < n; ++f) {
          coordsFromFlat(f, bsh, coords);
          bool inB = true;
          uint64_t tot = 0;
          bool strideBad = td.base.poison;
          for (size_t d = 0; d < rank; ++d) {
            int64_t off = idx64[d] + coords[d];
            if (off < 0 || off >= shape64[d]) inB = false;
            if (td.strides[d].poison) strideBad = true;
            tot += static_cast<uint64_t>(off) * td.strides[d].bits;
          }
          if (!inB) continue;
          if (strideBad) {
            ec.st.setUB("descriptor_store poison base/stride");
            return true;
          }
          ec.st.storeBytes(td.base.bits + tot * nb, vt.elems[f], vt.elemTy);
        }
        return true;
      })
      .Case<triton::DescriptorGatherOp>([&](auto o) {
        const auto &td = std::get<CTensorDesc>(ec.env[o.getDesc()]);
        const auto &xOffT = std::get<CTensor>(ec.env[o.getXOffsets()]);
        CElem yOffE = std::get<CTensor>(ec.env[o.getYOffset()]).elems[0];
        Type rty = o.getType();
        auto bsh = getShapeVec(rty);
        if (bsh.size() != 2 || td.shape.size() != 2) {
          ec.st.err = "tt.descriptor_gather requires 2D descriptor";
          return false;
        }
        if (yOffE.poison || td.shape[0].poison || td.shape[1].poison) {
          ec.st.setUB("descriptor_gather poison index/shape");
          return true;
        }
        Type ety = getElemType(rty);
        unsigned nb = mlirScalarByteWidth(ety);
        int64_t shape0 = static_cast<int64_t>(maskU(td.shape[0].bits, 32));
        int64_t shape1 = static_cast<int64_t>(maskU(td.shape[1].bits, 32));
        int64_t y64 = toS(yOffE.bits, 32);
        bool strideBad = td.base.poison || td.strides[0].poison || td.strides[1].poison;
        CElem padElem{false, 0};
        if (td.padNaN && isa<FloatType>(ety))
          padElem = CElem{false, fromAPF(llvm::APFloat::getNaN(fpSem(ety)))};
        CTensor out{bsh, ety, {}};
        out.elems.reserve(static_cast<size_t>(bsh[0] * bsh[1]));
        for (int64_t r = 0; r < bsh[0]; ++r) {
          CElem xe = xOffT.elems[static_cast<size_t>(r)];
          if (xe.poison) {
            ec.st.setUB("descriptor_gather poison x_offset");
            return true;
          }
          int64_t off0 = toS(xe.bits, 32);
          bool rowOk = (off0 >= 0 && off0 < shape0);
          for (int64_t c = 0; c < bsh[1]; ++c) {
            int64_t off1 = y64 + c;
            if (!rowOk || off1 < 0 || off1 >= shape1) {
              out.elems.push_back(padElem);
              continue;
            }
            if (strideBad) {
              ec.st.setUB("descriptor_gather poison base/stride");
              return true;
            }
            uint64_t tot = static_cast<uint64_t>(off0) * td.strides[0].bits +
                           static_cast<uint64_t>(off1) * td.strides[1].bits;
            out.elems.push_back(ec.st.loadBytes(td.base.bits + tot * nb, nb, ety));
          }
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::DescriptorScatterOp>([&](auto o) {
        const auto &td = std::get<CTensorDesc>(ec.env[o.getDesc()]);
        const auto &xOffT = std::get<CTensor>(ec.env[o.getXOffsets()]);
        CElem yOffE = std::get<CTensor>(ec.env[o.getYOffset()]).elems[0];
        const auto &vt = std::get<CTensor>(ec.env[o.getSrc()]);
        auto bsh = vt.shape;
        if (bsh.size() != 2 || td.shape.size() != 2) {
          ec.st.err = "tt.descriptor_scatter requires 2D descriptor";
          return false;
        }
        if (yOffE.poison || td.shape[0].poison || td.shape[1].poison) {
          ec.st.setUB("descriptor_scatter poison index/shape");
          return true;
        }
        unsigned nb = mlirScalarByteWidth(vt.elemTy);
        int64_t shape0 = static_cast<int64_t>(maskU(td.shape[0].bits, 32));
        int64_t shape1 = static_cast<int64_t>(maskU(td.shape[1].bits, 32));
        int64_t y64 = toS(yOffE.bits, 32);
        bool strideBad = td.base.poison || td.strides[0].poison || td.strides[1].poison;
        for (int64_t r = 0; r < bsh[0]; ++r) {
          CElem xe = xOffT.elems[static_cast<size_t>(r)];
          if (xe.poison) {
            ec.st.setUB("descriptor_scatter poison x_offset");
            return true;
          }
          int64_t off0 = toS(xe.bits, 32);
          bool rowOk = (off0 >= 0 && off0 < shape0);
          for (int64_t c = 0; c < bsh[1]; ++c) {
            int64_t off1 = y64 + c;
            if (!rowOk || off1 < 0 || off1 >= shape1) continue;
            if (strideBad) {
              ec.st.setUB("descriptor_scatter poison base/stride");
              return true;
            }
            uint64_t tot = static_cast<uint64_t>(off0) * td.strides[0].bits +
                           static_cast<uint64_t>(off1) * td.strides[1].bits;
            ec.st.storeBytes(td.base.bits + tot * nb,
                             vt.elems[static_cast<size_t>(r * bsh[1] + c)], vt.elemTy);
          }
        }
        return true;
      })
      .Case<LLVM::AssumeOp>([&](auto o) {
        CElem c = std::get<CTensor>(ec.env[o.getCond()]).elems[0];
        if (c.poison || (c.bits & 1) == 0) ec.st.setUB("llvm.intr.assume false");
        return true;
      })
      .Case<triton::AssertOp>([&](auto o) {
        for (const auto &e : std::get<CTensor>(ec.env[o.getCondition()]).elems)
          if (e.poison || (e.bits & 1) == 0) ec.st.setUB("tt.assert false");
        return true;
      })
      .Case<triton::GetProgramIdOp>([&](auto o) {
        ec.setR(op, 0, CTensor{{}, o.getType(), {{false, ec.st.progId[static_cast<unsigned>(o.getAxis())]}}});
        return true;
      })
      .Case<triton::GetNumProgramsOp>([&](auto o) {
        ec.setR(op, 0, CTensor{{}, o.getType(), {{false, ec.st.numProgs[static_cast<unsigned>(o.getAxis())]}}});
        return true;
      })
      .Case<triton::ExternElementwiseOp>([&](auto o) {
        const auto &a = std::get<CTensor>(ec.env[o.getSrcs()[0]]);
        Type rty = o.getType(), dstEt = getElemType(rty);
        unsigned dbw = mlirScalarBitWidth(dstEt);
        CTensor out{getShapeVec(rty), dstEt, {}};
        for (size_t i = 0; i < a.elems.size(); ++i) {
          uint64_t h = 0x123456789ABCDEF0ULL;
          bool p = false;
          for (Value v : o.getSrcs()) {
            const auto &tv = std::get<CTensor>(ec.env[v]);
            if (tv.elems[i].poison) p = true;
            h = (h * 1315423911ULL) ^ tv.elems[i].bits;
          }
          out.elems.push_back({p, maskU(h, dbw)});
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::amdgpu::MakeBufferDescOp>([&](auto o) {
        auto ptrTy = cast<triton::PointerType>(o.getBase().getType());
        ec.setR(op, 0, CBufferDesc{std::get<CTensor>(ec.env[o.getBase()]).elems[0],
                                   std::get<CTensor>(ec.env[o.getNumRecords()]).elems[0],
                                   ptrTy.getPointeeType()});
        return true;
      })
      .Case<triton::amdgpu::BufferLoadOp>([&](auto o) {
        CElem base{false, 0}, nrec{false, static_cast<uint64_t>(triton::amdgpu::kDefaultBufferSizeBytes)};
        if (std::holds_alternative<CBufferDesc>(ec.env[o.getPtr()])) {
          base = std::get<CBufferDesc>(ec.env[o.getPtr()]).base;
          nrec = std::get<CBufferDesc>(ec.env[o.getPtr()]).numRecords;
        } else {
          base = std::get<CTensor>(ec.env[o.getPtr()]).elems[0];
        }
        const auto &ot = std::get<CTensor>(ec.env[o.getOffsets()]);
        const CTensor *mt = o.getMask() ? &std::get<CTensor>(ec.env[o.getMask()]) : nullptr;
        const CTensor *otherT = o.getOther() ? &std::get<CTensor>(ec.env[o.getOther()]) : nullptr;
        const CTensor *stT = o.getSoffset() ? &std::get<CTensor>(ec.env[o.getSoffset()]) : nullptr;
        Type rty = o.getType(), ety = getElemType(rty);
        unsigned nb = mlirScalarByteWidth(ety);
        CTensor out{getShapeVec(rty), ety, {}};
        for (size_t i = 0; i < ot.elems.size(); ++i) {
          bool m = true;
          if (mt) {
            if (mt->elems[i].poison) { ec.st.setUB("buffer_load poison mask"); return true; }
            m = (mt->elems[i].bits & 1) != 0;
          }
          if (!m) { out.elems.push_back(otherT ? otherT->elems[i] : CElem{false, 0}); continue; }
          CElem es = stT ? ((stT->elems.size() == 1) ? stT->elems[0] : stT->elems[i]) : CElem{false, 0};
          if (base.poison || nrec.poison || ot.elems[i].poison || es.poison) {
            ec.st.setUB("buffer_load poison operand");
            return true;
          }
          uint64_t tot = static_cast<uint64_t>(static_cast<uint32_t>(ot.elems[i].bits) * nb) +
                         static_cast<uint64_t>(static_cast<uint32_t>(es.bits) * nb);
          out.elems.push_back((tot + nb <= static_cast<uint32_t>(nrec.bits))
                                  ? ec.st.loadBytes(base.bits + tot, nb, ety)
                                  : CElem{false, 0});
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<triton::amdgpu::BufferStoreOp>([&](auto o) {
        CElem base{false, 0}, nrec{false, static_cast<uint64_t>(triton::amdgpu::kDefaultBufferSizeBytes)};
        if (std::holds_alternative<CBufferDesc>(ec.env[o.getPtr()])) {
          base = std::get<CBufferDesc>(ec.env[o.getPtr()]).base;
          nrec = std::get<CBufferDesc>(ec.env[o.getPtr()]).numRecords;
        } else {
          base = std::get<CTensor>(ec.env[o.getPtr()]).elems[0];
        }
        const auto &vt = std::get<CTensor>(ec.env[o.getValue()]);
        const auto &ot = std::get<CTensor>(ec.env[o.getOffsets()]);
        const CTensor *mt = o.getMask() ? &std::get<CTensor>(ec.env[o.getMask()]) : nullptr;
        const CTensor *stT = o.getSoffset() ? &std::get<CTensor>(ec.env[o.getSoffset()]) : nullptr;
        unsigned nb = mlirScalarByteWidth(vt.elemTy);
        for (size_t i = 0; i < ot.elems.size(); ++i) {
          bool m = true;
          if (mt) {
            if (mt->elems[i].poison) { ec.st.setUB("buffer_store poison mask"); return true; }
            m = (mt->elems[i].bits & 1) != 0;
          }
          if (!m) continue;
          CElem es = stT ? ((stT->elems.size() == 1) ? stT->elems[0] : stT->elems[i]) : CElem{false, 0};
          if (base.poison || nrec.poison || ot.elems[i].poison || es.poison) {
            ec.st.setUB("buffer_store poison operand");
            return true;
          }
          uint64_t tot = static_cast<uint64_t>(static_cast<uint32_t>(ot.elems[i].bits) * nb) +
                         static_cast<uint64_t>(static_cast<uint32_t>(es.bits) * nb);
          if (tot + nb <= static_cast<uint32_t>(nrec.bits))
            ec.st.storeBytes(base.bits + tot, vt.elems[i], vt.elemTy);
        }
        return true;
      })
      .Default([](Operation *) -> std::optional<bool> { return std::nullopt; });
}

} // namespace veriton
