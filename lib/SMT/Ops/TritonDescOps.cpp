#include "../OpRegistry.h"

#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

using namespace mlir;

namespace veriton {

namespace {

static Elem makeDescPadElem(ExecContext &ec, const TensorDescVal &td, Type ety) {
  Z3Ctx &ctx = ec.ctx();
  bool needRB = ec.st.shared().mem.trackFPRawBits && isa<FloatType>(ety) && !isFP8E4M3FN(ety);
  std::optional<Z3Expr> zeroRB;
  if (needRB)
    zeroRB = ctx.bvVal(0, mlirScalarBitWidth(ety));
  Elem zeroElem{defaultScalarVal(ctx, ety, ec.st.mem.ptrBits()), ctx.boolVal(true), zeroRB,
                std::nullopt};
  if (auto ft = dyn_cast<FloatType>(ety); ft && !td.padNaN.isFalse()) {
    llvm::APFloat nanF = llvm::APFloat::getNaN(ft.getFloatSemantics());
    std::optional<Z3Expr> nanRB;
    if (needRB)
      nanRB = apIntToBV(ctx, nanF.bitcastToAPInt());
    Elem nanElem{apFloatToFP(ctx, nanF, ety), ctx.boolVal(true), nanRB, std::nullopt};
    return td.padNaN.isTrue() ? nanElem : iteElem(ctx, td.padNaN, nanElem, zeroElem);
  }
  return zeroElem;
}

static bool isValidRankReducedDescShape(llvm::ArrayRef<int64_t> accessShape,
                                        llvm::ArrayRef<int64_t> descBlockShape) {
  if (accessShape.size() > descBlockShape.size())
    return false;
  size_t drop = descBlockShape.size() - accessShape.size();
  for (size_t i = 0; i < drop; ++i)
    if (descBlockShape[i] != 1)
      return false;
  for (size_t i = 0; i < accessShape.size(); ++i)
    if (descBlockShape[drop + i] != accessShape[i])
      return false;
  return true;
}

template <typename Fn>
static bool forEachDescElem(ExecContext &ec, const TensorDescVal &td, ValueRange indices,
                            llvm::ArrayRef<int64_t> bsh, Type ety, Fn &&fn) {
  Z3Ctx &ctx = ec.ctx();
  unsigned nbytes = mlirScalarByteWidth(ety);
  unsigned ptrBits = ec.st.mem.ptrBits();
  size_t rank = bsh.size(), numel = numelFromShape(bsh);
  if (rank == 0 || indices.size() != rank || td.shape.size() != rank || td.strides.size() != rank) {
    ec.st.errorMsg = "Invalid tensor descriptor rank or index count";
    return false;
  }

  std::vector<Elem> idxElems;
  idxElems.reserve(rank);
  for (Value iv : indices)
    idxElems.push_back(std::get<TensorVal>(ec.env[iv]).elems[0]);

  Z3Expr zero64 = ctx.bvVal(0, 64), elemBytes64 = ctx.bvVal(nbytes, 64);
  Z3Expr metaOk = ctx.boolVal(true), strideOk = td.base.np;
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

  // Hoist 1D per-dimension bounds checks and stride multiplies so an MxN block
  // creates O(M + N) Z3 nodes instead of O(M * N).
  std::vector<std::vector<Z3Expr>> dimInBounds(rank);
  std::vector<std::vector<Z3Expr>> dimTerm(rank);
  for (size_t d = 0; d < rank; ++d) {
    dimInBounds[d].reserve(static_cast<size_t>(bsh[d]));
    dimTerm[d].reserve(static_cast<size_t>(bsh[d]));
    for (int64_t c = 0; c < bsh[d]; ++c) {
      Z3Expr off = idx64[d].bvadd(ctx.bvVal(static_cast<uint64_t>(c), 64));
      dimInBounds[d].push_back(off.bvsge(zero64).land(off.bvslt(shape64[d])));
      dimTerm[d].push_back(off.bvmul(td.strides[d].val));
    }
  }

  llvm::SmallVector<int64_t, 4> coords;
  for (size_t f = 0; f < numel; ++f) {
    coordsFromFlat(f, bsh, coords);
    Z3Expr inBounds = dimInBounds[0][static_cast<size_t>(coords[0])];
    Z3Expr totalOff64 = dimTerm[0][static_cast<size_t>(coords[0])];
    for (size_t d = 1; d < rank; ++d) {
      size_t c = static_cast<size_t>(coords[d]);
      inBounds = inBounds.land(dimInBounds[d][c]);
      totalOff64 = totalOff64.bvadd(dimTerm[d][c]);
    }
    Z3Expr byteOff = totalOff64.bvmul(elemBytes64);
    if (ptrBits < 64)
      byteOff = byteOff.extract(ptrBits - 1, 0);
    Z3Expr active = ec.pathCond.land(inBounds);
    ec.st.addUB(active.land(strideOk.lnot()));
    fn(f, td.base.val.bvadd(byteOff), inBounds, active);
  }
  return true;
}

template <typename Fn>
static bool forEachGatherScatterElem(ExecContext &ec, const TensorDescVal &td, Value xOffV,
                                     Value yOffV, llvm::ArrayRef<int64_t> bsh, Type ety,
                                     const char *opLabel, Fn &&fn) {
  const auto &xOffT = std::get<TensorVal>(ec.env[xOffV]);
  if (bsh.size() != 2 || td.shape.size() != 2 || td.strides.size() != 2 ||
      xOffT.numel() != static_cast<size_t>(bsh[0])) {
    ec.st.errorMsg = std::string(opLabel) + " requires 2D descriptor with matching offsets";
    return false;
  }
  Z3Ctx &ctx = ec.ctx();
  const Elem &yOffE = std::get<TensorVal>(ec.env[yOffV]).elems[0];
  unsigned nbytes = mlirScalarByteWidth(ety);
  unsigned ptrBits = ec.st.mem.ptrBits();
  Z3Expr zero64 = ctx.bvVal(0, 64), elemBytes64 = ctx.bvVal(nbytes, 64);
  Z3Expr shape0 = td.shape[0].val.zext(64 - td.shape[0].val.bvSize());
  Z3Expr shape1 = td.shape[1].val.zext(64 - td.shape[1].val.bvSize());
  Z3Expr y64 = (yOffE.val.bvSize() < 64) ? yOffE.val.sext(64 - yOffE.val.bvSize()) : yOffE.val;
  ec.st.addUB(ec.pathCond.land(yOffE.np.land(td.shape[0].np).land(td.shape[1].np).lnot()));
  Z3Expr strideOk = td.base.np.land(td.strides[0].np).land(td.strides[1].np);

  std::vector<Z3Expr> colOk, colTerm;
  colOk.reserve(static_cast<size_t>(bsh[1]));
  colTerm.reserve(static_cast<size_t>(bsh[1]));
  for (int64_t c = 0; c < bsh[1]; ++c) {
    Z3Expr off1 = y64.bvadd(ctx.bvVal(static_cast<uint64_t>(c), 64));
    colOk.push_back(off1.bvsge(zero64).land(off1.bvslt(shape1)));
    colTerm.push_back(off1.bvmul(td.strides[1].val));
  }

  for (int64_t r = 0; r < bsh[0]; ++r) {
    const Elem &xe = xOffT.elems[static_cast<size_t>(r)];
    ec.st.addUB(ec.pathCond.land(xe.np.lnot()));
    Z3Expr off0 = (xe.val.bvSize() < 64) ? xe.val.sext(64 - xe.val.bvSize()) : xe.val;
    Z3Expr rowOk = off0.bvsge(zero64).land(off0.bvslt(shape0));
    Z3Expr rowTerm = off0.bvmul(td.strides[0].val);
    for (int64_t c = 0; c < bsh[1]; ++c) {
      size_t cu = static_cast<size_t>(c);
      Z3Expr inBounds = rowOk.land(colOk[cu]);
      Z3Expr byteOff = rowTerm.bvadd(colTerm[cu]).bvmul(elemBytes64);
      if (ptrBits < 64)
        byteOff = byteOff.extract(ptrBits - 1, 0);
      Z3Expr active = ec.pathCond.land(inBounds);
      ec.st.addUB(active.land(strideOk.lnot()));
      fn(static_cast<size_t>(r * bsh[1] + c), td.base.val.bvadd(byteOff), inBounds, active);
    }
  }
  return true;
}

template <typename Fn>
static void forEachBufferElem(ExecContext &ec, Value ptrV, Value offsV, Value maskV, Value soffV,
                              Type ety, Fn &&fn) {
  Z3Ctx &ctx = ec.ctx();
  const SymVal &baseSym = ec.env[ptrV];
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
  const auto &offT = std::get<TensorVal>(ec.env[offsV]);
  const TensorVal *maskT = maskV ? &std::get<TensorVal>(ec.env[maskV]) : nullptr;
  const TensorVal *soffT = soffV ? &std::get<TensorVal>(ec.env[soffV]) : nullptr;

  unsigned nbytes = mlirScalarByteWidth(ety);
  Z3Expr elemBytes32 = ctx.bvVal(nbytes, 32), elemBytes64 = ctx.bvVal(nbytes, 64);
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
      if (sv.bvSize() > 32)
        sv = sv.extract(31, 0);
      else if (sv.bvSize() < 32)
        sv = sv.sext(32 - sv.bvSize());
      sOffBytes32 = sv.bvmul(elemBytes32);
    }
    ec.st.addUB(active.land(basePtr.np.lnot().lor(numRec.np.lnot()).lor(offNp.lnot())));
    Z3Expr totalOff64 = vOffBytes32.zext(32).bvadd(sOffBytes32.zext(32));
    Z3Expr inBounds = totalOff64.bvadd(elemBytes64).bvule(numRec64);
    fn(i, basePtr.val.bvadd(totalOff64), m, inBounds, active.land(inBounds));
  }
}

} // namespace

template <> struct OpSMT<triton::MakeTensorDescOp> {
  static bool toSMT(triton::MakeTensorDescOp o, ExecContext &ec) {
    auto descTy = o.getType();
    auto bsh = descTy.getShape();
    size_t blockNumel = 0;
    if (bsh.empty() || !numelFromShapeChecked(bsh, blockNumel) ||
        o.getShape().size() != bsh.size() || o.getStrides().size() != bsh.size()) {
      ec.st.errorMsg = "Invalid tt.make_tensor_descriptor rank or block shape";
      return false;
    }
    TensorDescVal td;
    td.base = std::get<TensorVal>(ec.env[o.getBase()]).elems[0];
    for (Value v : o.getShape())
      td.shape.push_back(std::get<TensorVal>(ec.env[v]).elems[0]);
    for (Value v : o.getStrides())
      td.strides.push_back(std::get<TensorVal>(ec.env[v]).elems[0]);
    td.blockShape.assign(bsh.begin(), bsh.end());
    td.elemType = descTy.getSignlessBlockType().getElementType();
    td.padNaN = ec.ctx().boolVal(o.getPadding() == triton::PaddingOption::PAD_NAN);
    ec.setRes(*o, 0, std::move(td));
    return true;
  }
};

template <> struct OpSMT<triton::DescriptorLoadOp> {
  static bool toSMT(triton::DescriptorLoadOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &td = std::get<TensorDescVal>(ec.env[o.getDesc()]);
    Type rty = o.getType();
    auto bsh = getShapeVec(rty);
    if (!isValidRankReducedDescShape(bsh, td.blockShape)) {
      ec.st.errorMsg = "Invalid tensor descriptor load block shape";
      return false;
    }
    Type ety = getElemType(rty);
    unsigned nbytes = mlirScalarByteWidth(ety);
    Elem padElem = makeDescPadElem(ec, td, ety);
    TensorVal out{bsh, ety, {}};
    out.elems.reserve(numelFromShape(bsh));
    if (!forEachDescElem(
            ec, td, o.getIndices(), td.blockShape, ety,
            [&](size_t, const Z3Expr &addr, const Z3Expr &inBounds, const Z3Expr &active) {
              Elem loaded = ec.st.loadBytes(addr, nbytes, ety, active);
              out.elems.push_back(iteElem(ctx, inBounds, loaded, padElem));
            }))
      return false;
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::DescriptorStoreOp> {
  static bool toSMT(triton::DescriptorStoreOp o, ExecContext &ec) {
    const auto &td = std::get<TensorDescVal>(ec.env[o.getDesc()]);
    const auto &valT = std::get<TensorVal>(ec.env[o.getSrc()]);
    if (!isValidRankReducedDescShape(valT.shape, td.blockShape)) {
      ec.st.errorMsg = "Invalid tensor descriptor store block shape";
      return false;
    }
    return forEachDescElem(ec, td, o.getIndices(), td.blockShape, valT.elemType,
                           [&](size_t f, const Z3Expr &addr, const Z3Expr &, const Z3Expr &active) {
                             ec.st.storeBytes(addr, valT.elems[f], valT.elemType, active);
                           });
  }
};

template <> struct OpSMT<triton::DescriptorGatherOp> {
  static bool toSMT(triton::DescriptorGatherOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &td = std::get<TensorDescVal>(ec.env[o.getDesc()]);
    Type rty = o.getType();
    auto bsh = getShapeVec(rty);
    Type ety = getElemType(rty);
    unsigned nbytes = mlirScalarByteWidth(ety);
    Elem padElem = makeDescPadElem(ec, td, ety);
    TensorVal out{bsh, ety, {}};
    out.elems.reserve(numelFromShape(bsh));
    if (!forEachGatherScatterElem(
            ec, td, o.getXOffsets(), o.getYOffset(), bsh, ety, "tt.descriptor_gather",
            [&](size_t, const Z3Expr &addr, const Z3Expr &inBounds, const Z3Expr &active) {
              Elem loaded = ec.st.loadBytes(addr, nbytes, ety, active);
              out.elems.push_back(iteElem(ctx, inBounds, loaded, padElem));
            }))
      return false;
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::DescriptorScatterOp> {
  static bool toSMT(triton::DescriptorScatterOp o, ExecContext &ec) {
    const auto &td = std::get<TensorDescVal>(ec.env[o.getDesc()]);
    const auto &valT = std::get<TensorVal>(ec.env[o.getSrc()]);
    return forEachGatherScatterElem(
        ec, td, o.getXOffsets(), o.getYOffset(), valT.shape, valT.elemType, "tt.descriptor_scatter",
        [&](size_t f, const Z3Expr &addr, const Z3Expr &, const Z3Expr &active) {
          ec.st.storeBytes(addr, valT.elems[f], valT.elemType, active);
        });
  }
};

template <> struct OpSMT<triton::amdgpu::MakeBufferDescOp> {
  static bool toSMT(triton::amdgpu::MakeBufferDescOp o, ExecContext &ec) {
    const auto &baseT = std::get<TensorVal>(ec.env[o.getBase()]);
    const auto &nrT = std::get<TensorVal>(ec.env[o.getNumRecords()]);
    auto ptrTy = cast<triton::PointerType>(o.getBase().getType());
    ec.setRes(*o, 0, BufferDescVal{baseT.elems[0], nrT.elems[0], ptrTy.getPointeeType()});
    return true;
  }
};

template <> struct OpSMT<triton::amdgpu::BufferLoadOp> {
  static bool toSMT(triton::amdgpu::BufferLoadOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    Type rty = o.getType(), ety = getElemType(rty);
    unsigned nbytes = mlirScalarByteWidth(ety);
    const TensorVal *otherT = o.getOther() ? &std::get<TensorVal>(ec.env[o.getOther()]) : nullptr;
    bool hasMask = static_cast<bool>(o.getMask());
    Elem zeroVal{defaultScalarVal(ctx, ety), ctx.boolVal(true)};
    TensorVal out{getShapeVec(rty), ety, {}};
    out.elems.reserve(numelFromShape(out.shape));
    forEachBufferElem(ec, o.getPtr(), o.getOffsets(), o.getMask(), o.getSoffset(), ety,
                      [&](size_t i, const Z3Expr &addr, const Z3Expr &m, const Z3Expr &inBounds,
                          const Z3Expr &active) {
                        Elem loaded = ec.st.loadBytes(addr, nbytes, ety, active);
                        Elem resActive = iteElem(ctx, inBounds, loaded, zeroVal);
                        if (hasMask) {
                          Elem fb = otherT ? otherT->elems[i] : zeroVal;
                          out.elems.push_back(iteElem(ctx, m, resActive, fb));
                        } else {
                          out.elems.push_back(resActive);
                        }
                      });
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::amdgpu::BufferStoreOp> {
  static bool toSMT(triton::amdgpu::BufferStoreOp o, ExecContext &ec) {
    const auto &valT = std::get<TensorVal>(ec.env[o.getValue()]);
    forEachBufferElem(
        ec, o.getPtr(), o.getOffsets(), o.getMask(), o.getSoffset(), valT.elemType,
        [&](size_t i, const Z3Expr &addr, const Z3Expr &, const Z3Expr &, const Z3Expr &active) {
          ec.st.storeBytes(addr, valT.elems[i], valT.elemType, active);
        });
    return true;
  }
};

void registerTritonDescSMTOps(SMTOpRegistry &reg) {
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
