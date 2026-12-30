#include "../EvalRegistry.h"

#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

using namespace mlir;

namespace veriton {

namespace {

static bool evalMaskedStore(EvalContext &ec, Value ptrV, Value valV, Value maskV) {
  const auto &pt = std::get<CTensor>(ec.env[ptrV]);
  const auto &vt = std::get<CTensor>(ec.env[valV]);
  const CTensor *mt = maskV ? &std::get<CTensor>(ec.env[maskV]) : nullptr;
  for (size_t i = 0; i < pt.elems.size(); ++i) {
    bool m = true;
    if (mt) {
      if (mt->elems[i].poison) {
        ec.st.setUB("store poison mask");
        return true;
      }
      m = (mt->elems[i].bits & 1) != 0;
    }
    if (m) {
      if (pt.elems[i].poison) {
        ec.st.setUB("store poison ptr");
        return true;
      }
      ec.st.storeBytes(pt.elems[i].bits, vt.elems[i], vt.elemTy);
    }
  }
  return true;
}

static bool evalMaskedLoad(Operation &op, EvalContext &ec, Value ptrV, Value maskV, Value otherV,
                           bool isVolatile, StringRef tag) {
  const auto &pt = std::get<CTensor>(ec.env[ptrV]);
  const CTensor *mt = maskV ? &std::get<CTensor>(ec.env[maskV]) : nullptr;
  const CTensor *ot = otherV ? &std::get<CTensor>(ec.env[otherV]) : nullptr;
  Type rty = op.getResult(0).getType(), ety = getElemType(rty);
  unsigned nb = mlirScalarByteWidth(ety);
  CTensor out{getShapeVec(rty), ety, {}};
  out.elems.reserve(pt.elems.size());
  for (size_t i = 0; i < pt.elems.size(); ++i) {
    bool m = true;
    if (mt) {
      if (mt->elems[i].poison) {
        ec.st.setUB((tag + " poison mask").str());
        return true;
      }
      m = (mt->elems[i].bits & 1) != 0;
    }
    if (m) {
      if (pt.elems[i].poison) {
        ec.st.setUB((tag + " poison ptr").str());
        return true;
      }
      out.elems.push_back(isVolatile ? ec.st.loadVolatileBytes(pt.elems[i].bits, nb, ety)
                                     : ec.st.loadBytes(pt.elems[i].bits, nb, ety));
    } else {
      out.elems.push_back(ot ? ot->elems[i] : CElem{true, 0});
    }
  }
  ec.setR(op, 0, std::move(out));
  return true;
}

static CElem makeDescPadElem(const CTensorDesc &td, Type ety) {
  if (td.padNaN && isa<FloatType>(ety))
    return {false, fromAPF(llvm::APFloat::getNaN(fpSem(ety)))};
  return {false, 0};
}

template <typename Fn>
static bool forEachDescElem(EvalContext &ec, const CTensorDesc &td, ArrayRef<int64_t> accessShape,
                            ValueRange indices, Type elemTy, StringRef opKind, StringRef tag,
                            Fn &&onElem) {
  if (!isValidRankReducedDescShape(accessShape, td.blockShape)) {
    ec.st.err = ("Invalid tensor descriptor " + opKind + " block shape").str();
    return false;
  }
  const auto &fullBsh = td.blockShape;
  unsigned nb = mlirScalarByteWidth(elemTy);
  size_t rank = fullBsh.size(), n = numelFromShape(fullBsh);
  if (rank == 0 || indices.size() != rank || td.shape.size() != rank || td.strides.size() != rank) {
    ec.st.err = "Invalid tensor descriptor rank or index count";
    return false;
  }
  std::vector<int64_t> idx64(rank), shape64(rank);
  for (size_t d = 0; d < rank; ++d) {
    CElem ie = std::get<CTensor>(ec.env[indices[d]]).elems[0];
    if (ie.poison || td.shape[d].poison) {
      ec.st.setUB((tag + " poison index/shape").str());
      return true;
    }
    idx64[d] = toS(ie.bits, 32);
    shape64[d] = static_cast<int64_t>(maskU(td.shape[d].bits, 32));
  }
  llvm::SmallVector<int64_t, 4> coords;
  for (size_t f = 0; f < n; ++f) {
    coordsFromFlat(f, fullBsh, coords);
    bool inB = true, strideBad = td.base.poison;
    uint64_t tot = 0;
    for (size_t d = 0; d < rank; ++d) {
      int64_t off = idx64[d] + coords[d];
      if (off < 0 || off >= shape64[d])
        inB = false;
      if (td.strides[d].poison)
        strideBad = true;
      tot += static_cast<uint64_t>(off) * td.strides[d].bits;
    }
    if (!inB) {
      onElem(f, false, 0);
      continue;
    }
    if (strideBad) {
      ec.st.setUB((tag + " poison base/stride").str());
      return true;
    }
    onElem(f, true, td.base.bits + tot * nb);
  }
  return true;
}

template <typename Fn>
static bool forEachGatherScatterElem(EvalContext &ec, const CTensorDesc &td, const CTensor &xOffT,
                                     Value yOffV, ArrayRef<int64_t> bsh, Type elemTy,
                                     StringRef opName, StringRef tag, Fn &&onElem) {
  CElem yOffE = std::get<CTensor>(ec.env[yOffV]).elems[0];
  if (bsh.size() != 2 || td.shape.size() != 2 || td.strides.size() != 2 ||
      xOffT.elems.size() != static_cast<size_t>(bsh[0])) {
    ec.st.err = (opName + " requires 2D descriptor with matching offsets").str();
    return false;
  }
  if (yOffE.poison || td.shape[0].poison || td.shape[1].poison) {
    ec.st.setUB((tag + " poison index/shape").str());
    return true;
  }
  unsigned nb = mlirScalarByteWidth(elemTy);
  int64_t shape0 = static_cast<int64_t>(maskU(td.shape[0].bits, 32));
  int64_t shape1 = static_cast<int64_t>(maskU(td.shape[1].bits, 32));
  int64_t y64 = toS(yOffE.bits, 32);
  bool strideBad = td.base.poison || td.strides[0].poison || td.strides[1].poison;
  unsigned xbw = mlirScalarBitWidth(xOffT.elemTy);
  for (int64_t r = 0; r < bsh[0]; ++r) {
    CElem xe = xOffT.elems[static_cast<size_t>(r)];
    if (xe.poison) {
      ec.st.setUB((tag + " poison x_offset").str());
      return true;
    }
    int64_t off0 = toS(xe.bits, xbw);
    bool rowOk = (off0 >= 0 && off0 < shape0);
    for (int64_t c = 0; c < bsh[1]; ++c) {
      size_t idx = static_cast<size_t>(r * bsh[1] + c);
      int64_t off1 = y64 + c;
      if (!rowOk || off1 < 0 || off1 >= shape1) {
        onElem(idx, false, 0);
        continue;
      }
      if (strideBad) {
        ec.st.setUB((tag + " poison base/stride").str());
        return true;
      }
      uint64_t tot = static_cast<uint64_t>(off0) * td.strides[0].bits +
                     static_cast<uint64_t>(off1) * td.strides[1].bits;
      onElem(idx, true, td.base.bits + tot * nb);
    }
  }
  return true;
}

template <typename Fn>
static bool forEachBufferElem(EvalContext &ec, Value ptrV, Value offsetsV, Value maskV,
                              Value soffsetV, unsigned nb, StringRef tag, Fn &&onElem) {
  CElem base{false, 0}, nrec{false, static_cast<uint64_t>(triton::amdgpu::kDefaultBufferSizeBytes)};
  if (std::holds_alternative<CBufferDesc>(ec.env[ptrV])) {
    const auto &bd = std::get<CBufferDesc>(ec.env[ptrV]);
    base = bd.base;
    nrec = bd.numRecords;
  } else {
    base = std::get<CTensor>(ec.env[ptrV]).elems[0];
  }
  const auto &ot = std::get<CTensor>(ec.env[offsetsV]);
  const CTensor *mt = maskV ? &std::get<CTensor>(ec.env[maskV]) : nullptr;
  const CTensor *stT = soffsetV ? &std::get<CTensor>(ec.env[soffsetV]) : nullptr;
  for (size_t i = 0; i < ot.elems.size(); ++i) {
    bool m = true;
    if (mt) {
      if (mt->elems[i].poison) {
        ec.st.setUB((tag + " poison mask").str());
        return true;
      }
      m = (mt->elems[i].bits & 1) != 0;
    }
    if (!m) {
      onElem(i, false, false, 0);
      continue;
    }
    CElem es = stT ? ((stT->elems.size() == 1) ? stT->elems[0] : stT->elems[i]) : CElem{false, 0};
    if (base.poison || nrec.poison || ot.elems[i].poison || es.poison) {
      ec.st.setUB((tag + " poison operand").str());
      return true;
    }
    uint64_t tot = static_cast<uint64_t>(static_cast<uint32_t>(ot.elems[i].bits) * nb) +
                   static_cast<uint64_t>(static_cast<uint32_t>(es.bits) * nb);
    onElem(i, true, tot + nb <= static_cast<uint32_t>(nrec.bits), base.bits + tot);
  }
  return true;
}

} // namespace

template <> struct OpEval<triton::LoadOp> {
  static bool eval(triton::LoadOp o, EvalContext &ec) {
    return evalMaskedLoad(*o, ec, o.getPtr(), o.getMask(), o.getOther(), o.getIsVolatile(), "load");
  }
};

template <> struct OpEval<triton::StoreOp> {
  static bool eval(triton::StoreOp o, EvalContext &ec) {
    return evalMaskedStore(ec, o.getPtr(), o.getValue(), o.getMask());
  }
};

template <> struct OpEval<triton::AtomicStoreOp> {
  static bool eval(triton::AtomicStoreOp o, EvalContext &ec) {
    return evalMaskedStore(ec, o.getPtr(), o.getValue(), o.getMask());
  }
};

template <> struct OpEval<triton::AtomicRMWOp> {
  static bool eval(triton::AtomicRMWOp o, EvalContext &ec) {
    const auto &pt = std::get<CTensor>(ec.env[o.getPtr()]);
    const auto &vt = std::get<CTensor>(ec.env[o.getVal()]);
    const CTensor *mt = o.getMask() ? &std::get<CTensor>(ec.env[o.getMask()]) : nullptr;
    std::optional<size_t> maskN = mt ? std::optional<size_t>(mt->elems.size()) : std::nullopt;
    if (!validateAtomicRMWOp(*o, pt.elems.size(), vt.elems.size(), maskN, ec.st.err))
      return false;
    unsigned nb = mlirScalarByteWidth(vt.elemTy), bw = mlirScalarBitWidth(vt.elemTy);
    bool isFP = isa<FloatType>(vt.elemTy);
    auto rmwOp = o.getAtomicRmwOp();
    CTensor out{vt.shape, vt.elemTy, {}};
    for (size_t i = 0; i < pt.elems.size(); ++i) {
      bool m = true;
      if (mt) {
        if (mt->elems[i].poison) {
          ec.st.setUB("atomic_rmw poison mask");
          return true;
        }
        m = (mt->elems[i].bits & 1) != 0;
      }
      if (m) {
        if (pt.elems[i].poison) {
          ec.st.setUB("atomic_rmw poison ptr");
          return true;
        }
        CElem old = ec.st.loadBytes(pt.elems[i].bits, nb, vt.elemTy);
        CElem ev = vt.elems[i];
        CElem nv{(rmwOp == triton::RMWOp::XCHG) ? ev.poison : (old.poison || ev.poison), 0,
                 (rmwOp == triton::RMWOp::XCHG) ? ev.anyZero : false};
        if (isFP && rmwOp != triton::RMWOp::XCHG && (old.anyZero || ev.anyZero))
          ec.st.approxHit = true;
        if (!nv.poison) {
          switch (rmwOp) {
          case triton::RMWOp::ADD:
            nv.bits = maskU(old.bits + ev.bits, bw);
            break;
          case triton::RMWOp::FADD: {
            auto f = toAPF(old.bits, vt.elemTy);
            f.add(toAPF(ev.bits, vt.elemTy), llvm::APFloat::rmNearestTiesToEven);
            nv.bits = fromAPFCanon(f);
            break;
          }
          case triton::RMWOp::AND:
            nv.bits = old.bits & ev.bits;
            break;
          case triton::RMWOp::OR:
            nv.bits = old.bits | ev.bits;
            break;
          case triton::RMWOp::XOR:
            nv.bits = old.bits ^ ev.bits;
            break;
          case triton::RMWOp::XCHG:
            nv.bits = ev.bits;
            break;
          case triton::RMWOp::MAX:
            nv.bits = isFP ? fromAPFCanon(llvm::maximumnum(toAPF(old.bits, vt.elemTy),
                                                           toAPF(ev.bits, vt.elemTy)))
                           : (toS(old.bits, bw) > toS(ev.bits, bw) ? old.bits : ev.bits);
            break;
          case triton::RMWOp::MIN:
            nv.bits = isFP ? fromAPFCanon(llvm::minimumnum(toAPF(old.bits, vt.elemTy),
                                                           toAPF(ev.bits, vt.elemTy)))
                           : (toS(old.bits, bw) < toS(ev.bits, bw) ? old.bits : ev.bits);
            break;
          case triton::RMWOp::UMAX:
            nv.bits = old.bits > ev.bits ? old.bits : ev.bits;
            break;
          case triton::RMWOp::UMIN:
            nv.bits = old.bits < ev.bits ? old.bits : ev.bits;
            break;
          }
        }
        ec.st.storeBytes(pt.elems[i].bits, nv, vt.elemTy);
        out.elems.push_back(old);
      } else {
        out.elems.push_back({true, 0});
      }
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::AtomicLoadOp> {
  static bool eval(triton::AtomicLoadOp o, EvalContext &ec) {
    return evalMaskedLoad(*o, ec, o.getPtr(), o.getMask(), Value{}, /*isVolatile=*/false,
                          "atomic_load");
  }
};

template <> struct OpEval<triton::AtomicCASOp> {
  static bool eval(triton::AtomicCASOp o, EvalContext &ec) {
    const auto &pt = std::get<CTensor>(ec.env[o.getPtr()]);
    const auto &ct = std::get<CTensor>(ec.env[o.getCmp()]);
    const auto &vt = std::get<CTensor>(ec.env[o.getVal()]);
    if (getElemType(o.getType()) != vt.elemTy || getShapeVec(o.getType()) != vt.shape ||
        ct.elemTy != vt.elemTy || ct.shape != vt.shape || pt.elems.size() != vt.elems.size()) {
      ec.st.err = "Unsupported tt.atomic_cas operand/result type mismatch";
      return false;
    }
    unsigned nb = mlirScalarByteWidth(vt.elemTy), bw = mlirScalarBitWidth(vt.elemTy);
    CTensor out{vt.shape, vt.elemTy, {}};
    for (size_t i = 0; i < pt.elems.size(); ++i) {
      if (pt.elems[i].poison || ct.elems[i].poison) {
        ec.st.setUB("atomic_cas poison ptr/cmp");
        return true;
      }
      CElem old = ec.st.loadBytes(pt.elems[i].bits, nb, vt.elemTy);
      if (old.poison) {
        ec.st.setUB("atomic_cas poison mem");
        return true;
      }
      if (isa<FloatType>(vt.elemTy) && (old.anyZero || ct.elems[i].anyZero))
        ec.st.approxHit = true;
      bool doSwap = maskU(old.bits, bw) == maskU(ct.elems[i].bits, bw);
      ec.st.storeBytes(pt.elems[i].bits, doSwap ? vt.elems[i] : old, vt.elemTy);
      out.elems.push_back(old);
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::MakeTensorDescOp> {
  static bool eval(triton::MakeTensorDescOp o, EvalContext &ec) {
    auto descTy = o.getType();
    auto bsh = descTy.getShape();
    size_t blockNumel = 0;
    if (bsh.empty() || !numelFromShapeChecked(bsh, blockNumel) ||
        o.getShape().size() != bsh.size() || o.getStrides().size() != bsh.size()) {
      ec.st.err = "Invalid tt.make_tensor_descriptor rank or block shape";
      return false;
    }
    CTensorDesc td;
    td.base = std::get<CTensor>(ec.env[o.getBase()]).elems[0];
    for (Value v : o.getShape())
      td.shape.push_back(std::get<CTensor>(ec.env[v]).elems[0]);
    for (Value v : o.getStrides())
      td.strides.push_back(std::get<CTensor>(ec.env[v]).elems[0]);
    td.blockShape.assign(bsh.begin(), bsh.end());
    td.elemTy = descTy.getSignlessBlockType().getElementType();
    td.padNaN = (o.getPadding() == triton::PaddingOption::PAD_NAN);
    ec.setR(*o, 0, std::move(td));
    return true;
  }
};

template <> struct OpEval<triton::DescriptorLoadOp> {
  static bool eval(triton::DescriptorLoadOp o, EvalContext &ec) {
    const auto &td = std::get<CTensorDesc>(ec.env[o.getDesc()]);
    Type rty = o.getType(), ety = getElemType(rty);
    auto bsh = getShapeVec(rty);
    unsigned nb = mlirScalarByteWidth(ety);
    CElem padElem = makeDescPadElem(td, ety);
    CTensor out{bsh, ety, {}};
    out.elems.reserve(numelFromShape(td.blockShape));
    if (!forEachDescElem(ec, td, bsh, o.getIndices(), ety, "load", "descriptor_load",
                         [&](size_t, bool inB, uint64_t addr) {
                           out.elems.push_back(inB ? ec.st.loadBytes(addr, nb, ety) : padElem);
                         }))
      return false;
    if (!ec.st.ub)
      ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::DescriptorStoreOp> {
  static bool eval(triton::DescriptorStoreOp o, EvalContext &ec) {
    const auto &td = std::get<CTensorDesc>(ec.env[o.getDesc()]);
    const auto &vt = std::get<CTensor>(ec.env[o.getSrc()]);
    return forEachDescElem(ec, td, vt.shape, o.getIndices(), vt.elemTy, "store", "descriptor_store",
                           [&](size_t f, bool inB, uint64_t addr) {
                             if (inB)
                               ec.st.storeBytes(addr, vt.elems[f], vt.elemTy);
                           });
  }
};

template <> struct OpEval<triton::DescriptorGatherOp> {
  static bool eval(triton::DescriptorGatherOp o, EvalContext &ec) {
    const auto &td = std::get<CTensorDesc>(ec.env[o.getDesc()]);
    const auto &xOffT = std::get<CTensor>(ec.env[o.getXOffsets()]);
    Type rty = o.getType(), ety = getElemType(rty);
    auto bsh = getShapeVec(rty);
    unsigned nb = mlirScalarByteWidth(ety);
    CElem padElem = makeDescPadElem(td, ety);
    CTensor out{bsh, ety, {}};
    if (bsh.size() == 2)
      out.elems.reserve(static_cast<size_t>(bsh[0] * bsh[1]));
    if (!forEachGatherScatterElem(ec, td, xOffT, o.getYOffset(), bsh, ety, "tt.descriptor_gather",
                                  "descriptor_gather", [&](size_t, bool inB, uint64_t addr) {
                                    out.elems.push_back(inB ? ec.st.loadBytes(addr, nb, ety)
                                                            : padElem);
                                  }))
      return false;
    if (!ec.st.ub)
      ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::DescriptorScatterOp> {
  static bool eval(triton::DescriptorScatterOp o, EvalContext &ec) {
    const auto &td = std::get<CTensorDesc>(ec.env[o.getDesc()]);
    const auto &xOffT = std::get<CTensor>(ec.env[o.getXOffsets()]);
    const auto &vt = std::get<CTensor>(ec.env[o.getSrc()]);
    return forEachGatherScatterElem(ec, td, xOffT, o.getYOffset(), vt.shape, vt.elemTy,
                                    "tt.descriptor_scatter", "descriptor_scatter",
                                    [&](size_t idx, bool inB, uint64_t addr) {
                                      if (inB)
                                        ec.st.storeBytes(addr, vt.elems[idx], vt.elemTy);
                                    });
  }
};

template <> struct OpEval<triton::amdgpu::MakeBufferDescOp> {
  static bool eval(triton::amdgpu::MakeBufferDescOp o, EvalContext &ec) {
    ec.setR(*o, 0,
            CBufferDesc{std::get<CTensor>(ec.env[o.getBase()]).elems[0],
                        std::get<CTensor>(ec.env[o.getNumRecords()]).elems[0]});
    return true;
  }
};

template <> struct OpEval<triton::amdgpu::BufferLoadOp> {
  static bool eval(triton::amdgpu::BufferLoadOp o, EvalContext &ec) {
    const CTensor *otherT = o.getOther() ? &std::get<CTensor>(ec.env[o.getOther()]) : nullptr;
    Type rty = o.getType(), ety = getElemType(rty);
    unsigned nb = mlirScalarByteWidth(ety);
    CTensor out{getShapeVec(rty), ety, {}};
    out.elems.reserve(std::get<CTensor>(ec.env[o.getOffsets()]).elems.size());
    if (!forEachBufferElem(ec, o.getPtr(), o.getOffsets(), o.getMask(), o.getSoffset(), nb,
                           "buffer_load", [&](size_t i, bool maskedIn, bool inB, uint64_t addr) {
                             if (!maskedIn)
                               out.elems.push_back(otherT ? otherT->elems[i] : CElem{false, 0});
                             else
                               out.elems.push_back(inB ? ec.st.loadBytes(addr, nb, ety)
                                                       : CElem{false, 0});
                           }))
      return false;
    if (!ec.st.ub)
      ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::amdgpu::BufferStoreOp> {
  static bool eval(triton::amdgpu::BufferStoreOp o, EvalContext &ec) {
    const auto &vt = std::get<CTensor>(ec.env[o.getValue()]);
    unsigned nb = mlirScalarByteWidth(vt.elemTy);
    return forEachBufferElem(ec, o.getPtr(), o.getOffsets(), o.getMask(), o.getSoffset(), nb,
                             "buffer_store", [&](size_t i, bool maskedIn, bool inB, uint64_t addr) {
                               if (maskedIn && inB)
                                 ec.st.storeBytes(addr, vt.elems[i], vt.elemTy);
                             });
  }
};

void registerTritonMemDescEvalOps(EvalOpRegistry &reg) {
  reg.add<triton::LoadOp>();
  reg.add<triton::StoreOp>();
  reg.add<triton::AtomicStoreOp>();
  reg.add<triton::AtomicRMWOp>();
  reg.add<triton::AtomicLoadOp>();
  reg.add<triton::AtomicCASOp>();
  reg.add<triton::MakeTensorDescOp>();
  reg.add<triton::DescriptorLoadOp>();
  reg.add<triton::DescriptorStoreOp>();
  reg.add<triton::DescriptorGatherOp>();
  reg.add<triton::DescriptorScatterOp>();
  reg.add<triton::amdgpu::MakeBufferDescOp>();
  reg.add<triton::amdgpu::BufferLoadOp>();
  reg.add<triton::amdgpu::BufferStoreOp>();
}

} // namespace veriton
