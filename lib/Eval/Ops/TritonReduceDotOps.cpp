#include "../EvalRegistry.h"

#include "triton/Dialect/Triton/IR/Dialect.h"

using namespace mlir;

namespace veriton {

template <> struct OpEval<triton::DotOp> {
  static bool eval(triton::DotOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getA()]);
    const auto &b = std::get<CTensor>(ec.env[o.getB()]);
    const auto &c = std::get<CTensor>(ec.env[o.getC()]);
    // Per Triton's DotOp spec, inputPrecision only applies to f32 inputs.
    if (o.getInputPrecision() != triton::InputPrecision::IEEE &&
        (a.elemTy.isF32() || b.elemTy.isF32()))
      ec.st.approxHit = true;
    if (o.getMaxNumImpreciseAcc() > 0 && (isa<Float8E4M3FNType, Float8E5M2Type>(a.elemTy) ||
                                          isa<Float8E4M3FNType, Float8E5M2Type>(b.elemTy)))
      ec.st.approxHit = true;
    DotDims dims;
    if (!validateDotOp(*o, dims, ec.st.err))
      return false;
    int64_t batch = dims.batch, M = dims.M, K = dims.K, N = dims.N;
    bool isFP = dims.isFP;
    unsigned abw = mlirScalarBitWidth(a.elemTy), bbw = mlirScalarBitWidth(b.elemTy),
             cbw = mlirScalarBitWidth(c.elemTy);
    CTensor out{getShapeVec(o.getType()), c.elemTy, {}};
    for (int64_t bi = 0; bi < batch; ++bi)
      for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
          CElem acc = c.elems[bi * M * N + m * N + n];
          for (int64_t k = 0; k < K; ++k) {
            CElem ea = a.elems[bi * M * K + m * K + k];
            CElem eb = b.elems[bi * K * N + k * N + n];
            if (acc.poison || ea.poison || eb.poison) {
              acc = {true, 0};
              continue;
            }
            if (isFP) {
              if (acc.anyZero || ea.anyZero || eb.anyZero)
                ec.st.approxHit = true;
              llvm::APFloat fa = toAPF(ea.bits, a.elemTy), fb = toAPF(eb.bits, b.elemTy),
                            fc = toAPF(acc.bits, c.elemTy);
              bool l = false;
              if (a.elemTy != c.elemTy)
                fa.convert(fpSem(c.elemTy), llvm::APFloat::rmNearestTiesToEven, &l);
              if (b.elemTy != c.elemTy)
                fb.convert(fpSem(c.elemTy), llvm::APFloat::rmNearestTiesToEven, &l);
              fa.multiply(fb, llvm::APFloat::rmNearestTiesToEven);
              fc.add(fa, llvm::APFloat::rmNearestTiesToEven);
              acc = {false, fromAPFCanon(fc)};
            } else {
              uint64_t va = static_cast<uint64_t>(toS(ea.bits, abw));
              uint64_t vb = static_cast<uint64_t>(toS(eb.bits, bbw));
              acc = {false, maskU(acc.bits + va * vb, cbw)};
            }
          }
          out.elems.push_back(acc);
        }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

namespace {

static bool evalAxisCombine(Operation &op, int32_t ax, ValueRange srcVals, Block &comb, bool isScan,
                            bool rev, EvalContext &ec) {
  size_t nIn = srcVals.size();
  std::vector<const CTensor *> srcs;
  srcs.reserve(nIn);
  for (Value v : srcVals)
    srcs.push_back(&std::get<CTensor>(ec.env[v]));
  auto ssh = srcs[0]->shape;
  if (ax < 0 || static_cast<size_t>(ax) >= ssh.size() || ssh[ax] <= 0) {
    ec.st.err = isScan ? "Unsupported scan axis" : "Unsupported reduction axis";
    return false;
  }
  int64_t axLen = ssh[ax];
  llvm::SmallVector<int64_t, 4> osh;
  for (size_t d = 0; d < ssh.size(); ++d)
    if (static_cast<int32_t>(d) != ax)
      osh.push_back(ssh[d]);
  size_t outCount = numelFromShape(osh);
  std::vector<std::vector<CElem>> outL(nIn);
  for (auto &v : outL) {
    if (isScan)
      v.resize(srcs[0]->elems.size());
    else
      v.reserve(outCount);
  }
  llvm::SmallVector<int64_t, 4> oc, sc;
  for (size_t of = 0; of < outCount; ++of) {
    coordsFromFlat(of, osh, oc);
    sc = oc;
    sc.insert(sc.begin() + ax, 0);
    std::vector<CVal> accs;
    for (int64_t step = 0; step < axLen; ++step) {
      sc[ax] = rev ? (axLen - 1 - step) : step;
      size_t fk = flatFromCoords(sc, ssh);
      std::vector<CVal> cur;
      cur.reserve(nIn);
      for (size_t r = 0; r < nIn; ++r)
        cur.push_back(CTensor{{}, srcs[r]->elemTy, {srcs[r]->elems[fk]}});
      if (step == 0) {
        accs = std::move(cur);
      } else {
        auto sub = ec.env;
        for (size_t r = 0; r < nIn; ++r) {
          sub[comb.getArgument(r)] = accs[r];
          sub[comb.getArgument(nIn + r)] = cur[r];
        }
        std::vector<CVal> nxt;
        if (!ec.execBlock(comb, sub, nxt, ec.rec))
          return false;
        if (ec.st.ub || ec.st.boundHit)
          return true;
        accs = std::move(nxt);
      }
      if (isScan) {
        for (size_t r = 0; r < nIn; ++r)
          outL[r][fk] = std::get<CTensor>(accs[r]).elems[0];
      }
    }
    if (!isScan) {
      for (size_t r = 0; r < nIn; ++r)
        outL[r].push_back(std::get<CTensor>(accs[r]).elems[0]);
    }
  }
  for (size_t r = 0; r < nIn; ++r) {
    Type rty = op.getResult(r).getType();
    ec.setR(op, r, CTensor{getShapeVec(rty), getElemType(rty), std::move(outL[r])});
  }
  return true;
}

} // namespace

template <> struct OpEval<triton::ReduceOp> {
  static bool eval(triton::ReduceOp o, EvalContext &ec) {
    return evalAxisCombine(*o, o.getAxis(), o.getSrcs(), o.getCombineOp().front(), /*isScan=*/false,
                           /*rev=*/false, ec);
  }
};

template <> struct OpEval<triton::ScanOp> {
  static bool eval(triton::ScanOp o, EvalContext &ec) {
    return evalAxisCombine(*o, o.getAxis(), o.getSrcs(), o.getCombineOp().front(), /*isScan=*/true,
                           o.getReverse(), ec);
  }
};

void registerTritonReduceDotEvalOps(EvalOpRegistry &reg) {
  reg.add<triton::DotOp>();
  reg.add<triton::ReduceOp>();
  reg.add<triton::ScanOp>();
  reg.addTerminator<triton::ReduceReturnOp>();
  reg.addTerminator<triton::ScanReturnOp>();
}

} // namespace veriton
