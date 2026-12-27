#include "veriton/Common.h"
#include "veriton/Eval.h"
#include "RegisterTritonDialects.h"
#include "veriton/Verifier.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"

#include <string>
#include <vector>

using namespace mlir;

static llvm::cl::OptionCategory VeritonCategory("Veriton Options");

static llvm::cl::list<std::string> InputFiles(llvm::cl::Positional,
                                              llvm::cl::desc("<input .mlir file(s)>"),
                                              llvm::cl::ZeroOrMore,
                                              llvm::cl::cat(VeritonCategory));

static llvm::cl::opt<std::string> PassesArg(
    "passes", llvm::cl::desc("MLIR pass pipeline to run on input (e.g. 'triton-combine')"),
    llvm::cl::init(""), llvm::cl::cat(VeritonCategory));

static llvm::cl::opt<std::string> FuncArg(
    "func", llvm::cl::desc("Verify only the named function"),
    llvm::cl::init(""), llvm::cl::cat(VeritonCategory));

static llvm::cl::opt<unsigned> UnrollArg(
    "unroll", llvm::cl::desc("Maximum loop unroll depth"),
    llvm::cl::init(8), llvm::cl::cat(VeritonCategory));

static llvm::cl::opt<unsigned> SrcUnrollArg(
    "src-unroll", llvm::cl::desc("Override loop unroll depth for source (0 = use --unroll)"),
    llvm::cl::init(0), llvm::cl::cat(VeritonCategory));

static llvm::cl::opt<unsigned> TgtUnrollArg(
    "tgt-unroll", llvm::cl::desc("Override loop unroll depth for target (0 = use --unroll)"),
    llvm::cl::init(0), llvm::cl::cat(VeritonCategory));

static llvm::cl::opt<unsigned> TimeoutArg(
    "timeout", llvm::cl::desc("Z3 solver timeout in ms"),
    llvm::cl::init(15000), llvm::cl::cat(VeritonCategory));

static llvm::cl::opt<bool> AllowPoisonInput(
    "allow-poison-input", llvm::cl::desc("Allow poison values on function inputs"),
    llvm::cl::init(false), llvm::cl::cat(VeritonCategory));

static llvm::cl::opt<bool> CheckAxisInfo(
    "check-axis-info", llvm::cl::desc("Check soundness of Triton's ModuleAxisInfoAnalysis in Z3"),
    llvm::cl::init(false), llvm::cl::cat(VeritonCategory));

static llvm::cl::opt<bool> ListOps(
    "list-ops", llvm::cl::desc("List all supported MLIR operations and exit"),
    llvm::cl::init(false), llvm::cl::cat(VeritonCategory));

static llvm::cl::opt<bool> ConcretePrecheck(
    "concrete-precheck",
    llvm::cl::desc("Run fast zero-Z3 concrete probes before SMT solving"),
    llvm::cl::init(false), llvm::cl::cat(VeritonCategory));

static llvm::cl::opt<bool> NoCheckMemory(
    "no-check-memory",
    llvm::cl::desc("Skip final global memory refinement check"),
    llvm::cl::init(false), llvm::cl::cat(VeritonCategory));

static llvm::cl::opt<bool> CexFull(
    "cex-full",
    llvm::cl::desc("Print full tensor counterexamples without truncating at 8 elements"),
    llvm::cl::init(false), llvm::cl::cat(VeritonCategory));

static llvm::cl::opt<bool> SmtStatsArg(
    "smt-stats",
    llvm::cl::desc("Print SMT solver statistics and memory abstraction metadata"),
    llvm::cl::init(false), llvm::cl::cat(VeritonCategory));

static llvm::cl::opt<bool> DumpSmtArg(
    "dump-smt",
    llvm::cl::desc("Dump issued SMT-LIB2 solver queries"),
    llvm::cl::init(false), llvm::cl::cat(VeritonCategory));

static llvm::cl::opt<bool> JsonOutput(
    "json",
    llvm::cl::desc("Emit verification results in JSON format"),
    llvm::cl::init(false), llvm::cl::cat(VeritonCategory));

static const char *statusName(veriton::VerifyStatus st) {
  switch (st) {
  case veriton::VerifyStatus::Correct: return "correct";
  case veriton::VerifyStatus::Incorrect: return "incorrect";
  case veriton::VerifyStatus::Unknown: return "unknown";
  case veriton::VerifyStatus::Error: return "error";
  }
  return "error";
}

static void printVerifyResult(const std::string &label, const veriton::VerifyResult &res) {
  llvm::outs() << "----------------------------------------\n";
  llvm::outs() << "Function: " << label << " (" << llvm::format("%.2f", res.elapsedSec) << "s)\n";
  switch (res.status) {
  case veriton::VerifyStatus::Correct:
    llvm::outs() << res.reason << "\n";
    break;
  case veriton::VerifyStatus::Incorrect:
    llvm::outs() << "Transformation doesn't verify!\n";
    llvm::outs() << "ERROR: " << res.reason << "\n";
    if (!res.counterexample.empty()) {
      llvm::outs() << "Example:\n";
      for (const auto &[k, v] : res.counterexample)
        llvm::outs() << "  " << k << " = " << v << "\n";
    }
    break;
  case veriton::VerifyStatus::Unknown:
    llvm::outs() << "UNKNOWN: " << res.reason << "\n";
    break;
  case veriton::VerifyStatus::Error:
    llvm::outs() << "VERITON_ERROR: " << res.reason << "\n";
    break;
  }
  if (SmtStatsArg) {
    llvm::outs() << "SMT stats: checks=" << res.stats.solverChecks
                 << " uf_fastpath=" << res.stats.ufFastPathHits
                 << " syntactic_fastpath=" << (res.stats.syntacticFastPath ? "yes" : "no")
                 << " mem_granularity=" << res.stats.memGranularity
                 << " ptr_bits=" << res.stats.ptrBits << "\n";
    if (!res.stats.z3Stats.empty())
      llvm::outs() << res.stats.z3Stats << "\n";
  }
  if (DumpSmtArg) {
    for (const auto &[qname, qtext] : res.smtQueries)
      llvm::outs() << "; === SMT query: " << qname << " ===\n" << qtext << "\n";
  }
}

static void printJsonResults(
    const std::vector<std::pair<std::string, veriton::VerifyResult>> &results,
    unsigned nCor, unsigned nInc, unsigned nUnk, unsigned nErr) {
  llvm::outs() << "{\n  \"results\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    const auto &[lbl, r] = results[i];
    llvm::outs() << "    {\n"
                 << "      \"function\": \"" << veriton::jsonEscape(lbl) << "\",\n"
                 << "      \"status\": \"" << statusName(r.status) << "\",\n"
                 << "      \"reason\": \"" << veriton::jsonEscape(r.reason) << "\",\n"
                 << "      \"elapsed_sec\": " << llvm::format("%.4f", r.elapsedSec) << ",\n"
                 << "      \"counterexample\": {";
    size_t j = 0;
    for (const auto &[k, v] : r.counterexample) {
      if (j++) llvm::outs() << ", ";
      llvm::outs() << "\"" << veriton::jsonEscape(k) << "\": \"" << veriton::jsonEscape(v) << "\"";
    }
    llvm::outs() << "}";
    if (SmtStatsArg) {
      llvm::outs() << ",\n      \"smt_stats\": {\"checks\": " << r.stats.solverChecks
                   << ", \"uf_fastpath\": " << r.stats.ufFastPathHits
                   << ", \"syntactic_fastpath\": " << (r.stats.syntacticFastPath ? "true" : "false")
                   << ", \"mem_granularity\": " << r.stats.memGranularity
                   << ", \"ptr_bits\": " << r.stats.ptrBits << "}";
    }
    llvm::outs() << "\n    }" << (i + 1 < results.size() ? "," : "") << "\n";
  }
  llvm::outs() << "  ],\n"
               << "  \"summary\": {\"correct\": " << nCor
               << ", \"incorrect\": " << nInc
               << ", \"unknown\": " << nUnk
               << ", \"error\": " << nErr << "}\n}\n";
}

int main(int argc, char **argv) {
  llvm::InitLLVM y(argc, argv);

  DialectRegistry registry;
  registerTritonDialects(registry);

  llvm::cl::SetVersionPrinter([](llvm::raw_ostream &os) {
    os << "Veriton (Z3 " << veriton::z3VersionString() << ")\n";
  });
  llvm::cl::HideUnrelatedOptions(VeritonCategory);
  llvm::cl::ParseCommandLineOptions(argc, argv, "Veriton: Z3 SMT Translation Validator for Triton MLIR\n");

  if (ListOps) {
    for (const auto &op : veriton::getSupportedSMTOps())
      llvm::outs() << op << "\n";
    return 0;
  }
  if (InputFiles.empty()) {
    llvm::errs() << "VERITON_ERROR: missing input .mlir file\n";
    return 2;
  }

  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();

  veriton::VerifyOptions opts;
  opts.maxUnroll = UnrollArg;
  opts.srcUnroll = SrcUnrollArg;
  opts.tgtUnroll = TgtUnrollArg;
  opts.timeoutMs = TimeoutArg;
  opts.allowPoisonInput = AllowPoisonInput;
  opts.checkMemory = !NoCheckMemory;
  opts.cexFull = CexFull;
  opts.smtStats = SmtStatsArg;
  opts.dumpSMT = DumpSmtArg;

  std::string err;

  // Mode A: Direct AxisInfo soundness check
  if (CheckAxisInfo) {
    auto mod = veriton::parseMLIRFile(ctx, InputFiles[0], err);
    if (!mod) {
      llvm::errs() << "VERITON_ERROR: " << err << "\n";
      return 2;
    }
    auto res = veriton::verifyAxisInfoSoundness(*mod, opts);
    if (JsonOutput) {
      veriton::VerifyResult vr;
      vr.status = res.status;
      vr.reason = res.reason;
      vr.elapsedSec = res.elapsedSec;
      vr.counterexample = res.counterexample;
      if (!res.offendingOp.empty())
        vr.counterexample["offending_op"] = res.offendingOp;
      unsigned nC = (res.status == veriton::VerifyStatus::Correct) ? 1 : 0;
      unsigned nI = (res.status == veriton::VerifyStatus::Incorrect) ? 1 : 0;
      unsigned nU = (res.status == veriton::VerifyStatus::Unknown) ? 1 : 0;
      unsigned nE = (res.status == veriton::VerifyStatus::Error) ? 1 : 0;
      printJsonResults({{"axis_info", std::move(vr)}}, nC, nI, nU, nE);
      if (res.status == veriton::VerifyStatus::Correct) return 0;
      if (res.status == veriton::VerifyStatus::Incorrect) return 1;
      return 2;
    }
    llvm::outs() << "----------------------------------------\n";
    llvm::outs() << "AxisInfo check (" << res.checkedValues << " values, "
                 << llvm::format("%.2f", res.elapsedSec) << "s)\n";
    if (res.status == veriton::VerifyStatus::Correct) {
      llvm::outs() << res.reason << "\n";
      return 0;
    }
    if (res.status == veriton::VerifyStatus::Incorrect) {
      llvm::outs() << "Transformation doesn't verify!\n";
      llvm::outs() << "ERROR: " << res.reason << "\n";
      llvm::outs() << "Op: " << res.offendingOp << "\n";
      for (const auto &[k, v] : res.counterexample)
        llvm::outs() << "  " << k << " = " << v << "\n";
      return 1;
    }
    llvm::outs() << "VERITON_ERROR: " << res.reason << "\n";
    return 2;
  }

  unsigned nCor = 0, nInc = 0, nUnk = 0, nErr = 0;
  std::vector<std::pair<std::string, veriton::VerifyResult>> recordedResults;
  auto tally = [&](const std::string &lbl, veriton::VerifyResult r) {
    if (!JsonOutput)
      printVerifyResult(lbl, r);
    switch (r.status) {
    case veriton::VerifyStatus::Correct: ++nCor; break;
    case veriton::VerifyStatus::Incorrect: ++nInc; break;
    case veriton::VerifyStatus::Unknown: ++nUnk; break;
    case veriton::VerifyStatus::Error: ++nErr; break;
    }
    if (JsonOutput)
      recordedResults.emplace_back(lbl, std::move(r));
  };

  auto verifyPair = [&](Operation *sf, Operation *tf) -> veriton::VerifyResult {
    if (ConcretePrecheck && !opts.allowPoisonInput) {
      unsigned su = opts.srcUnroll ? opts.srcUnroll : opts.maxUnroll;
      unsigned tu = opts.tgtUnroll ? opts.tgtUnroll : opts.maxUnroll;
      auto ref = veriton::tryConcretePrecheck(sf, tf, su, tu, opts.checkMemory);
      if (ref.found)
        return {veriton::VerifyStatus::Incorrect, std::move(ref.reason),
                std::move(ref.counterexample), 0.0};
    }
    return veriton::verifyFunctions(sf, tf, opts);
  };

  auto verifyPairModules = [&](ModuleOp srcMod, ModuleOp tgtMod) {
    for (const auto &[nm, sf] : veriton::listDefinedFuncs(srcMod, FuncArg)) {
      Operation *tf = veriton::findFuncByName(tgtMod, nm);
      if (!tf) {
        tally(nm, {veriton::VerifyStatus::Error, "Function missing in tgt", {}, 0.0});
        continue;
      }
      tally(nm, verifyPair(sf, tf));
    }
  };

  if (InputFiles.size() == 2) {
    auto srcMod = veriton::parseMLIRFile(ctx, InputFiles[0], err);
    if (!srcMod) { llvm::errs() << "VERITON_ERROR: " << err << "\n"; return 2; }
    auto tgtMod = veriton::parseMLIRFile(ctx, InputFiles[1], err);
    if (!tgtMod) { llvm::errs() << "VERITON_ERROR: " << err << "\n"; return 2; }
    verifyPairModules(*srcMod, *tgtMod);
  } else if (!PassesArg.empty()) {
    auto srcMod = veriton::parseMLIRFile(ctx, InputFiles[0], err);
    if (!srcMod) { llvm::errs() << "VERITON_ERROR: " << err << "\n"; return 2; }
    OwningOpRef<ModuleOp> tgtMod = cast<ModuleOp>(srcMod->clone());
    bool verifierFailed = false;
    if (!veriton::runPassPipeline(ctx, *tgtMod, PassesArg, err, verifierFailed)) {
      if (verifierFailed) {
        llvm::outs() << "Transformation doesn't verify!\n";
        llvm::outs() << "ERROR: " << err << "\n";
        return 1;
      }
      llvm::errs() << "VERITON_ERROR: " << err << "\n";
      return 2;
    }
    verifyPairModules(*srcMod, *tgtMod);
  } else {
    auto mod = veriton::parseMLIRFile(ctx, InputFiles[0], err);
    if (!mod) { llvm::errs() << "VERITON_ERROR: " << err << "\n"; return 2; }
    Operation *sf = veriton::findFuncByName(*mod, "src");
    Operation *tf = veriton::findFuncByName(*mod, "tgt");
    if (!sf || !tf) {
      llvm::errs() << "VERITON_ERROR: Expected @src and @tgt in " << InputFiles[0] << "\n";
      return 2;
    }
    tally("src => tgt", verifyPair(sf, tf));
  }

  if (JsonOutput) {
    printJsonResults(recordedResults, nCor, nInc, nUnk, nErr);
  } else {
    llvm::outs() << "\nSummary:\n"
                 << "  " << nCor << " correct transformations\n"
                 << "  " << nInc << " incorrect transformations\n"
                 << "  " << nUnk << " failed-to-prove transformations\n"
                 << "  " << nErr << " Veriton errors\n";
  }

  return (nInc > 0 || nErr > 0) ? 1 : 0;
}
