// veriton-exec: Z3 symbolic single-function executor for Triton MLIR (akin to alive-exec).
// Symbolically executes each function to check definedness, UB reachability, and return poison,
// reporting concrete Z3 witnesses and counterexamples.

#include "veriton/Common.h"
#include "veriton/Verifier.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"

#include <map>
#include <string>

using namespace mlir;

static llvm::cl::OptionCategory VeritonExecCategory("Veriton-Exec Options");

static llvm::cl::opt<std::string> InputFile(llvm::cl::Positional,
                                            llvm::cl::desc("<input .mlir file>"),
                                            llvm::cl::init(""), llvm::cl::cat(VeritonExecCategory));

static llvm::cl::opt<std::string> FuncArg("func", llvm::cl::desc("Execute only the named function"),
                                          llvm::cl::init(""), llvm::cl::cat(VeritonExecCategory));

static llvm::cl::list<std::string>
    ArgVals("arg", llvm::cl::desc("Pin input argument to concrete value: <idx>=<val>"),
            llvm::cl::cat(VeritonExecCategory));

static llvm::cl::opt<unsigned> UnrollArg("unroll", llvm::cl::desc("Maximum loop unroll depth"),
                                         llvm::cl::init(8), llvm::cl::cat(VeritonExecCategory));

static llvm::cl::opt<unsigned> SmtTimeoutArg("smt-to", llvm::cl::desc("Z3 solver timeout in ms"),
                                             llvm::cl::init(15000),
                                             llvm::cl::cat(VeritonExecCategory));

static llvm::cl::opt<bool>
    AllowPoisonInput("allow-poison-input", llvm::cl::desc("Allow poison values on function inputs"),
                     llvm::cl::init(false), llvm::cl::cat(VeritonExecCategory));

static llvm::cl::opt<bool>
    CheckUB("check-ub", llvm::cl::desc("Exit with code 1 if UB is reachable on any input"),
            llvm::cl::init(false), llvm::cl::cat(VeritonExecCategory));

static llvm::cl::opt<bool>
    CheckPoison("check-poison",
                llvm::cl::desc("Exit with code 1 if any non-UB execution returns poison"),
                llvm::cl::init(false), llvm::cl::cat(VeritonExecCategory));

static llvm::cl::opt<bool>
    CexFull("cex-full",
            llvm::cl::desc("Print full tensor witnesses without truncating at 8 elements"),
            llvm::cl::init(false), llvm::cl::cat(VeritonExecCategory));

static void printModel(const std::string &header, const std::map<std::string, std::string> &m) {
  if (m.empty())
    return;
  llvm::outs() << header << ":\n";
  for (const auto &[k, v] : m)
    llvm::outs() << "  " << k << " = " << v << "\n";
}

int main(int argc, char **argv) {
  llvm::InitLLVM y(argc, argv);

  DialectRegistry registry;
  veriton::registerVeritonDialects(registry);

  llvm::cl::SetVersionPrinter([](llvm::raw_ostream &os) {
    os << "Veriton-Exec (Z3 " << veriton::z3VersionString() << ")\n";
  });
  llvm::cl::HideUnrelatedOptions(VeritonExecCategory);
  llvm::cl::ParseCommandLineOptions(
      argc, argv, "Veriton-Exec: Z3 Symbolic Single-Function Executor for Triton MLIR\n");

  if (InputFile.empty()) {
    llvm::errs() << "VERITON_ERROR: missing input .mlir file\n";
    return 2;
  }
  if (UnrollArg == 0) {
    llvm::errs() << "VERITON_ERROR: --unroll must be >= 1\n";
    return 2;
  }

  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();

  std::string err;
  auto mod = veriton::parseMLIRFile(ctx, InputFile, err);
  if (!mod) {
    llvm::errs() << "VERITON_ERROR: " << err << "\n";
    return 2;
  }

  veriton::ExecOptions opts;
  opts.maxUnroll = UnrollArg;
  opts.timeoutMs = SmtTimeoutArg;
  opts.allowPoisonInput = AllowPoisonInput;
  opts.cexFull = CexFull;
  if (!veriton::parseArgAssignments(ArgVals, opts.pinnedArgs, err)) {
    llvm::errs() << "VERITON_ERROR: " << err << "\n";
    return 2;
  }

  auto funcs = veriton::listDefinedFuncs(*mod, FuncArg);
  if (funcs.empty()) {
    llvm::errs() << "VERITON_ERROR: No matching defined functions found\n";
    return 2;
  }
  llvm::SmallVector<Operation *, 8> fnOps;
  for (const auto &[name, fn] : funcs)
    fnOps.push_back(fn);
  if (!veriton::validateArgIndices(fnOps, opts.pinnedArgs, err)) {
    llvm::errs() << "VERITON_ERROR: " << err << "\n";
    return 2;
  }

  bool anyFail = false;
  bool anyErr = false;
  for (const auto &[name, fn] : funcs) {
    veriton::ExecOptions fnOpts = opts;
    if (funcs.size() > 1) {
      unsigned arity = cast<FunctionOpInterface>(fn).getNumArguments();
      std::erase_if(fnOpts.pinnedArgs, [arity](const auto &kv) { return kv.first >= arity; });
    }
    auto r = veriton::executeFunction(fn, fnOpts);
    llvm::outs() << "----------------------------------------\n";
    llvm::outs() << "Function: @" << name << " (" << llvm::format("%.2f", r.elapsedSec) << "s)\n";
    switch (r.outcome) {
    case veriton::ExecOutcome::DefinedAndUBFree:
      llvm::outs() << (r.hitUnrollBound
                           ? "Status: UB-free (defined executions exist, within unroll bound)\n"
                           : "Status: UB-free (defined executions exist)\n");
      printModel("Sample defined execution", r.definedExample);
      break;
    case veriton::ExecOutcome::UBReachable:
      llvm::outs() << "Status: UB reachable\n";
      printModel("UB counterexample", r.ubCounterexample);
      printModel("Sample defined execution", r.definedExample);
      if (CheckUB)
        anyFail = true;
      break;
    case veriton::ExecOutcome::AlwaysUB:
      llvm::outs() << "Status: Always UB\n";
      printModel("UB counterexample", r.ubCounterexample);
      anyFail = true;
      break;
    case veriton::ExecOutcome::Unknown:
      llvm::outs() << "UNKNOWN: " << r.reason << "\n";
      if (r.ubReachable) {
        printModel("UB counterexample", r.ubCounterexample);
        if (CheckUB)
          anyFail = true;
      }
      anyErr = true;
      break;
    case veriton::ExecOutcome::Error:
      llvm::outs() << "VERITON_ERROR: " << r.reason << "\n";
      anyErr = true;
      break;
    }
    if (r.definedReachable) {
      if (r.poisonReturnReachable) {
        llvm::outs() << "Return poison: reachable\n";
        printModel("Poison return counterexample", r.poisonCounterexample);
        if (CheckPoison)
          anyFail = true;
      } else if (r.outcome != veriton::ExecOutcome::Unknown &&
                 r.outcome != veriton::ExecOutcome::Error) {
        llvm::outs() << "Return poison: unreachable\n";
      }
    }
  }

  if (anyFail)
    return 1;
  return anyErr ? 2 : 0;
}
