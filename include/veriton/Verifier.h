#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "veriton/Semantics.h"
#include <map>
#include <string>
#include <vector>

namespace veriton {

enum class VerifyStatus { Correct, Incorrect, Unknown, Error };

struct SMTStats {
  unsigned solverChecks = 0;
  unsigned ufFastPathHits = 0;
  bool syntacticFastPath = false;
  unsigned memGranularity = 1;
  unsigned ptrBits = 64;
  std::string z3Stats;
};

struct VerifyResult {
  VerifyStatus status = VerifyStatus::Error;
  std::string reason;
  std::map<std::string, std::string> counterexample;
  double elapsedSec = 0.0;
  SMTStats stats;
  std::vector<std::pair<std::string, std::string>> smtQueries;
  bool hasSmtStats = false;
};

struct VerifyOptions {
  unsigned maxUnroll = 8;
  unsigned srcUnroll = 0; // 0 => inherit maxUnroll
  unsigned tgtUnroll = 0; // 0 => inherit maxUnroll
  unsigned timeoutMs = 15000;
  bool allowPoisonInput = false;
  bool checkMemory = true;
  bool cexFull = false;
  bool smtStats = false;
  bool dumpSMT = false;
  std::string funcFilter;
};

// Verify refinement: tgtFunc refines srcFunc
VerifyResult verifyFunctions(mlir::Operation *srcFunc, mlir::Operation *tgtFunc,
                             const VerifyOptions &opts);

// Directly verify soundness of Triton's ModuleAxisInfoAnalysis on every SSA value
// inside `mod`: checks contiguity, divisibility, constancy, and constantValue in Z3!
struct AxisInfoCheckResult {
  VerifyStatus status = VerifyStatus::Correct;
  std::string reason;
  std::string offendingOp;
  std::map<std::string, std::string> counterexample;
  unsigned checkedValues = 0;
  double elapsedSec = 0.0;
  SMTStats stats;
  std::vector<std::pair<std::string, std::string>> smtQueries;
  bool hasSmtStats = false;
};

AxisInfoCheckResult verifyAxisInfoSoundness(mlir::ModuleOp mod, const VerifyOptions &opts);

// Symbolic single-function execution in Z3 (in the spirit of alive-exec):
// checks definedness, UB reachability, return poison reachability, and prints
// concrete witnesses / counterexamples.
enum class ExecOutcome { DefinedAndUBFree, UBReachable, AlwaysUB, Unknown, Error };

struct ExecOptions {
  unsigned maxUnroll = 8;
  unsigned timeoutMs = 15000;
  bool allowPoisonInput = false;
  bool cexFull = false;
  std::map<unsigned, std::string> pinnedArgs; // arg index -> concrete hex/int/fp literal
};

struct ExecResult {
  ExecOutcome outcome = ExecOutcome::Error;
  bool definedReachable = false;
  bool ubReachable = false;
  bool poisonReturnReachable = false;
  bool hitUnrollBound = false;
  std::string reason;
  std::map<std::string, std::string> definedExample;
  std::map<std::string, std::string> ubCounterexample;
  std::map<std::string, std::string> poisonCounterexample;
  double elapsedSec = 0.0;
};

ExecResult executeFunction(mlir::Operation *funcOp, const ExecOptions &opts);

} // namespace veriton
