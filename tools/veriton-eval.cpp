// Independent Zero-Z3 Concrete MLIR Evaluator CLI for Triton.

#include "veriton/Common.h"
#include "veriton/Eval.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"

#include <string>
#include <vector>

using namespace mlir;

namespace {

static llvm::cl::OptionCategory VeritonEvalCategory("Veriton-Eval Options");

static llvm::cl::list<std::string> InputFiles(llvm::cl::Positional,
                                              llvm::cl::desc("<input .mlir file(s)>"),
                                              llvm::cl::ZeroOrMore,
                                              llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<std::string> PassesArg(
    "passes",
    llvm::cl::desc("MLIR pass pipeline to run on input (default: Triton TTIR pipeline when a "
                   "single file lacks @src/@tgt)"),
    llvm::cl::init(""), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<std::string> FuncArg("func",
                                          llvm::cl::desc("Evaluate only the named function"),
                                          llvm::cl::init(""), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::list<std::string> ArgVals("arg",
                                           llvm::cl::desc("Concrete arg assignment: <idx>=<val>"),
                                           llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::list<std::string>
    MemInitVals("mem", llvm::cl::desc("Initial global memory bytes: <addr>=<hexbytes>"),
                llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<std::string>
    ProgramIdArg("program-id", llvm::cl::desc("Concrete program_id triple: x[,y[,z]]"),
                 llvm::cl::init(""), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<std::string>
    NumProgramsArg("num-programs", llvm::cl::desc("Concrete num_programs triple: x[,y[,z]]"),
                   llvm::cl::init(""), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<unsigned> UnrollArg("unroll", llvm::cl::desc("Max loop unroll bound"),
                                         llvm::cl::init(8), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<unsigned>
    SrcUnrollArg("src-unroll",
                 llvm::cl::desc("Override loop unroll bound for source (0 = use --unroll)"),
                 llvm::cl::init(0), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<unsigned>
    TgtUnrollArg("tgt-unroll",
                 llvm::cl::desc("Override loop unroll bound for target (0 = use --unroll)"),
                 llvm::cl::init(0), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<bool> CheckAxisInfo("check-axis-info",
                                         llvm::cl::desc("Verify concrete AxisInfo violation"),
                                         llvm::cl::init(false), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<bool>
    EvalSingle("eval",
               llvm::cl::desc("Evaluate single function(s) concretely and print outcome/returns"),
               llvm::cl::init(false), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<bool> ListOps("list-ops",
                                   llvm::cl::desc("List all supported MLIR operations and exit"),
                                   llvm::cl::init(false), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<bool>
    CexFull("cex-full",
            llvm::cl::desc("Print full tensor returns without truncating at 8 elements"),
            llvm::cl::init(false), llvm::cl::cat(VeritonEvalCategory));
static llvm::cl::opt<bool>
    DumpMem("dump-mem", llvm::cl::desc("Print written global memory bytes in --eval mode"),
            llvm::cl::init(false), llvm::cl::cat(VeritonEvalCategory));

static bool parseMemInits(const llvm::cl::list<std::string> &rawList, veriton::MemInitList &out,
                          std::string &err) {
  out.clear();
  for (const std::string &raw : rawList) {
    size_t eq = raw.find('=');
    if (eq == std::string::npos || eq == 0) {
      err = "malformed --mem (expected <addr>=<hexbytes>): " + raw;
      return false;
    }
    llvm::StringRef addrStr = llvm::StringRef(raw).substr(0, eq).trim();
    llvm::StringRef hexStr = llvm::StringRef(raw).substr(eq + 1).trim();
    uint64_t addr = 0;
    if (!veriton::parseU64(addrStr, addr)) {
      err = "invalid --mem address: " + addrStr.str();
      return false;
    }
    if (hexStr.starts_with("0x") || hexStr.starts_with("0X"))
      hexStr = hexStr.drop_front(2);
    if (hexStr.empty()) {
      err = "empty hex byte string in --mem: " + raw;
      return false;
    }
    if ((hexStr.size() & 1U) != 0) {
      err = "odd-length hex byte string in --mem: " + raw;
      return false;
    }
    std::vector<uint8_t> bytes;
    bytes.reserve(hexStr.size() / 2);
    for (size_t i = 0; i < hexStr.size(); i += 2) {
      unsigned hi = llvm::hexDigitValue(hexStr[i]);
      unsigned lo = llvm::hexDigitValue(hexStr[i + 1]);
      if (hi == ~0U || lo == ~0U) {
        err = "non-hex character in --mem: " + raw;
        return false;
      }
      bytes.push_back(static_cast<uint8_t>((hi << 4) | lo));
    }
    if (!bytes.empty() && addr > UINT64_MAX - (bytes.size() - 1)) {
      err = "address overflow in --mem: " + raw;
      return false;
    }
    out.emplace_back(addr, std::move(bytes));
  }
  return true;
}

static bool parseGridTriple(llvm::StringRef raw, uint32_t out[3], llvm::StringRef flagName,
                            std::string &err) {
  if (raw.empty())
    return true;
  llvm::SmallVector<llvm::StringRef, 4> parts;
  raw.split(parts, ',');
  if (parts.empty() || parts.size() > 3) {
    err = "invalid " + flagName.str() + " (expected x[,y[,z]]): " + raw.str();
    return false;
  }
  for (size_t i = 0; i < parts.size(); ++i) {
    llvm::StringRef p = parts[i].trim();
    uint64_t v = 0;
    if (!veriton::parseU64(p, v) || v > 0x7fffffffULL) {
      err = "invalid " + flagName.str() + " component: " + p.str();
      return false;
    }
    out[i] = static_cast<uint32_t>(v);
  }
  return true;
}

static bool buildArgsOrPrint(Operation *fn, const std::map<unsigned, std::string> &argMap,
                             std::vector<veriton::CVal> &args) {
  std::string err;
  bool isUnsup = false;
  if (veriton::buildConcreteArgs(fn, argMap, args, err, isUnsup))
    return true;
  if (isUnsup)
    llvm::outs() << "EVAL_UNSUPPORTED: " << err << "\n";
  else
    llvm::errs() << "EVAL_ERROR: " << err << "\n";
  return false;
}

static int comparePair(Operation *sf, Operation *tf, llvm::StringRef fnName,
                       const veriton::ConcreteRunConfig &cfg) {
  std::string sigErr;
  if (!veriton::checkFuncPairCompatible(sf, tf, sigErr, /*evalStyle=*/true)) {
    llvm::errs() << "EVAL_ERROR: " << sigErr << " (in @" << fnName << ")\n";
    return 2;
  }
  std::vector<veriton::CVal> args;
  if (!buildArgsOrPrint(sf, cfg.argMap, args))
    return 2;

  auto sFI = cast<FunctionOpInterface>(sf);
  auto tFI = cast<FunctionOpInterface>(tf);
  veriton::EvalState sSt, tSt;
  veriton::applyConcreteConfig(sSt, cfg, cfg.srcUnroll ? cfg.srcUnroll : cfg.maxUnroll);
  veriton::applyConcreteConfig(tSt, cfg, cfg.tgtUnroll ? cfg.tgtUnroll : cfg.maxUnroll);
  for (unsigned i = 0; i < args.size(); ++i) {
    if (!std::holds_alternative<veriton::CTensor>(args[i]))
      continue;
    const auto &tv = std::get<veriton::CTensor>(args[i]);
    veriton::checkConcreteArgHintsUB(tv, sFI.getArgAttrDict(i), sSt, "entry");
    veriton::checkConcreteArgHintsUB(tv, tFI.getArgAttrDict(i), tSt, "tgt");
  }
  std::vector<veriton::CVal> sRets, tRets;
  if (!sSt.ub && !veriton::ConcreteExec(sSt).execFunc(sf, args, sRets)) {
    llvm::outs() << "EVAL_UNSUPPORTED: src (@" << fnName << "): " << sSt.err << "\n";
    return 2;
  }
  if (!tSt.ub && !veriton::ConcreteExec(tSt).execFunc(tf, args, tRets)) {
    llvm::outs() << "EVAL_UNSUPPORTED: tgt (@" << fnName << "): " << tSt.err << "\n";
    return 2;
  }
  if (sSt.boundHit || tSt.boundHit) {
    llvm::outs() << "EVAL_BOUND_HIT (in @" << fnName << ")\n";
    return 2;
  }
  if (sSt.approxHit || tSt.approxHit) {
    llvm::outs() << "EVAL_APPROX: unmodeled approximation encountered (in @" << fnName << ")\n";
    return 2;
  }
  if (sSt.ub) {
    llvm::outs() << "DISAGREE_SRC_UB: " << sSt.ubReason << " (in @" << fnName << ")\n";
    return 3;
  }

  auto diff = veriton::compareConcreteRuns(sf->getContext(), sSt, tSt, sRets, tRets,
                                           /*checkMemory=*/true, /*checkOOBBeforeReturns=*/false);
  switch (diff.kind) {
  case veriton::ConcreteDiffKind::Equal:
    return 0;
  case veriton::ConcreteDiffKind::Unsupported:
    llvm::outs() << "EVAL_UNSUPPORTED: " << diff.detail << "\n";
    return 2;
  case veriton::ConcreteDiffKind::Error:
    llvm::errs() << "EVAL_ERROR: " << diff.detail << " (in @" << fnName << ")\n";
    return 2;
  case veriton::ConcreteDiffKind::TargetUB:
    llvm::outs() << "CONFIRMED_UB: " << diff.detail << " (in @" << fnName << ")\n";
    return 1;
  case veriton::ConcreteDiffKind::OOBReadUB:
    llvm::outs() << "CONFIRMED_OOB_READ_UB: " << diff.detail << "\n";
    return 1;
  case veriton::ConcreteDiffKind::OOBWriteUB:
    llvm::outs() << "CONFIRMED_OOB_WRITE_UB: " << diff.detail << "\n";
    return 1;
  case veriton::ConcreteDiffKind::ReturnPoison:
  case veriton::ConcreteDiffKind::ReturnVal:
    llvm::outs() << "CONFIRMED_VAL: " << diff.detail << "\n";
    return 1;
  case veriton::ConcreteDiffKind::GlobalMem:
    llvm::outs() << "CONFIRMED_MEM: " << diff.detail << "\n";
    return 1;
  case veriton::ConcreteDiffKind::Volatile:
    llvm::outs() << "CONFIRMED_VOLATILE: " << diff.detail << "\n";
    return 1;
  }
  return 0;
}

static int evalSingleFunc(Operation *fn, const std::string &name,
                          const veriton::ConcreteRunConfig &cfg) {
  auto fi = cast<FunctionOpInterface>(fn);
  std::vector<veriton::CVal> args;
  if (!buildArgsOrPrint(fn, cfg.argMap, args))
    return 2;

  veriton::EvalState st;
  veriton::applyConcreteConfig(st, cfg, cfg.maxUnroll);
  for (unsigned i = 0; i < args.size(); ++i)
    if (std::holds_alternative<veriton::CTensor>(args[i]))
      veriton::checkConcreteArgHintsUB(std::get<veriton::CTensor>(args[i]), fi.getArgAttrDict(i),
                                       st, "entry");
  std::vector<veriton::CVal> rets;
  if (!st.ub && !veriton::ConcreteExec(st).execFunc(fn, args, rets)) {
    llvm::outs() << "EVAL_UNSUPPORTED: " << st.err << "\n";
    return 2;
  }
  if (st.boundHit) {
    llvm::outs() << "EVAL_BOUND_HIT\n";
    return 2;
  }
  if (st.approxHit) {
    llvm::outs() << "EVAL_APPROX: unmodeled approximation encountered\n";
    return 2;
  }
  llvm::outs() << "----------------------------------------\n";
  llvm::outs() << "Function: @" << name << "\n";
  if (st.ub) {
    llvm::outs() << "Outcome: UB (" << st.ubReason << ")\n";
    return 1;
  }
  llvm::outs() << "Outcome: OK\n";
  bool anyPoison = false;
  for (size_t i = 0; i < rets.size(); ++i) {
    if (veriton::hasAnyPoison(rets[i]))
      anyPoison = true;
    std::string formatted = veriton::fmtCVal(rets[i], fn->getContext(), CexFull);
    if (!formatted.empty())
      llvm::outs() << "  ret_" << i << " = " << formatted << "\n";
  }
  llvm::outs() << "Return poison: " << (anyPoison ? "yes" : "no") << "\n";
  if (DumpMem) {
    for (uint64_t a : st.writeAddrs) {
      auto it = st.mem.find(a);
      llvm::outs() << "  mem[0x" << llvm::format_hex_no_prefix(a, 1) << "] = ";
      if (it != st.mem.end() && it->second.first)
        llvm::outs() << "poison\n";
      else
        llvm::outs() << "0x"
                     << llvm::format_hex_no_prefix(it != st.mem.end()
                                                       ? it->second.second
                                                       : veriton::EvalState::initByte(a),
                                                   2)
                     << "\n";
    }
  }
  return 0;
}

static int evalError(llvm::StringRef msg) {
  llvm::errs() << "EVAL_ERROR: " << msg << "\n";
  return 2;
}

} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM y(argc, argv);
  DialectRegistry reg;
  veriton::registerVeritonDialects(reg);
  llvm::cl::SetVersionPrinter([](llvm::raw_ostream &os) { os << "Veriton-Eval (zero-Z3)\n"; });
  llvm::cl::HideUnrelatedOptions(VeritonEvalCategory);
  llvm::cl::ParseCommandLineOptions(argc, argv,
                                    "Veriton-Eval: Zero-Z3 Concrete MLIR Evaluator for Triton\n");

  if (ListOps) {
    for (const auto &op : veriton::getSupportedEvalOps())
      llvm::outs() << op << "\n";
    return 0;
  }
  if (InputFiles.empty())
    return evalError("missing input .mlir file");
  if (InputFiles.size() > 2)
    return evalError("expected at most 2 input .mlir files");
  if (InputFiles.size() == 2 && !PassesArg.empty())
    return evalError("cannot combine 2 input files with --passes");
  if (EvalSingle && CheckAxisInfo)
    return evalError("cannot combine --eval with --check-axis-info");
  if ((EvalSingle || CheckAxisInfo) && InputFiles.size() > 1)
    return evalError("cannot combine --eval/--check-axis-info with 2 input files");
  if ((EvalSingle || CheckAxisInfo) && !PassesArg.empty())
    return evalError("cannot combine --eval/--check-axis-info with --passes");
  if (UnrollArg == 0)
    return evalError("--unroll must be >= 1");

  MLIRContext ctx(reg);
  ctx.loadAllAvailableDialects();

  std::string err;
  veriton::ConcreteRunConfig cfg;
  cfg.maxUnroll = UnrollArg;
  cfg.srcUnroll = SrcUnrollArg;
  cfg.tgtUnroll = TgtUnrollArg;
  if (!veriton::parseArgAssignments(ArgVals, cfg.argMap, err) ||
      !parseMemInits(MemInitVals, cfg.memInits, err) ||
      !parseGridTriple(ProgramIdArg, cfg.progId, "--program-id", err) ||
      !parseGridTriple(NumProgramsArg, cfg.numProgs, "--num-programs", err))
    return evalError(err);

  for (int d = 0; d < 3; ++d) {
    if (cfg.numProgs[d] == 0)
      return evalError("--num-programs components must be >= 1");
    if (cfg.progId[d] >= cfg.numProgs[d]) {
      if (NumProgramsArg.empty()) {
        if (cfg.progId[d] >= 0x7fffffffU)
          return evalError("--program-id=" + std::to_string(cfg.progId[d]) +
                           " exceeds maximum valid i32 grid size");
        cfg.numProgs[d] = cfg.progId[d] + 1;
      } else {
        return evalError("--program-id must be < --num-programs");
      }
    }
  }

  if (EvalSingle) {
    auto mod = veriton::parseMLIRFile(ctx, InputFiles[0], err);
    if (!mod)
      return evalError(err);
    auto funcs = veriton::listDefinedFuncs(*mod, FuncArg);
    if (funcs.empty())
      return evalError("No matching defined functions found");
    llvm::SmallVector<Operation *, 8> fnOps;
    for (const auto &[nm, fn] : funcs)
      fnOps.push_back(fn);
    if (!veriton::validateArgIndices(fnOps, cfg.argMap, err))
      return evalError(err);
    bool anyFail = false;
    bool anyErr = false;
    for (const auto &[nm, fn] : funcs) {
      int rc = evalSingleFunc(fn, nm, cfg);
      if (rc == 1)
        anyFail = true;
      else if (rc == 2)
        anyErr = true;
    }
    if (anyFail)
      return 1;
    return anyErr ? 2 : 0;
  }

  if (CheckAxisInfo) {
    auto mod = veriton::parseMLIRFile(ctx, InputFiles[0], err);
    if (!mod)
      return evalError(err);
    auto res = veriton::runConcreteAxisInfoCheck(*mod, FuncArg, cfg);
    (res.toStderr ? llvm::errs() : llvm::outs()) << res.message << "\n";
    return res.exitCode;
  }

  veriton::LoadedComparison loaded;
  if (!veriton::loadComparisonPairs(ctx, InputFiles, PassesArg, FuncArg, loaded)) {
    if (loaded.verifierFailed) {
      llvm::outs() << "CONFIRMED_INVALID_MLIR: " << loaded.error << "\n";
      return 1;
    }
    return evalError(loaded.error);
  }
  llvm::SmallVector<Operation *, 8> srcOps;
  for (const auto &p : loaded.pairs)
    srcOps.push_back(p.src);
  if (!veriton::validateArgIndices(srcOps, cfg.argMap, err))
    return evalError(err);
  bool sawSrcUB = false;
  for (const auto &p : loaded.pairs) {
    if (!p.tgt)
      return evalError("missing @" + p.label);
    int rc = comparePair(p.src, p.tgt, p.label, cfg);
    if (rc == 1 || rc == 2)
      return rc;
    if (rc == 3)
      sawSrcUB = true;
  }
  if (sawSrcUB)
    return 3;
  llvm::outs() << "DISAGREE_EQUAL\n";
  return 0;
}
