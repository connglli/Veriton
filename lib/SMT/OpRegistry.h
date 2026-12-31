#pragma once

#include "SemanticsDetail.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"

#include <cassert>
#include <optional>
#include <string>
#include <vector>

namespace veriton {

// Primary template specialized per MLIR operation type:
//   template <> struct OpSMT<mlir::arith::AddIOp> {
//     static bool toSMT(mlir::arith::AddIOp op, ExecContext &ec);
//   };
template <typename OpT> struct OpSMT;

using SMTHandler = bool (*)(mlir::Operation &op, ExecContext &ec);

class SMTOpRegistry {
public:
  static const SMTOpRegistry &instance();

  template <typename OpT> void add() {
    llvm::StringRef name = OpT::getOperationName();
    assert(!handlers_.count(name) && "Duplicate SMT op registration");
    handlers_[name] = [](mlir::Operation &op, ExecContext &ec) {
      return OpSMT<OpT>::toSMT(mlir::cast<OpT>(op), ec);
    };
  }

  // Register an op by canonical string name (for ops without a linked C++ class).
  void addNamed(llvm::StringRef opName, SMTHandler fn) {
    assert(!handlers_.count(opName) && "Duplicate named SMT op registration");
    handlers_[opName] = fn;
  }

  // Register a terminator or structural op handled directly by the block/CFG
  // executor so supportedOps() is derived automatically without manual lists.
  template <typename OpT> void addTerminator() { terminators_.insert(OpT::getOperationName()); }

  // O(1) hash dispatch by MLIR op name. Returns std::nullopt if unregistered.
  std::optional<bool> dispatch(mlir::Operation &op, ExecContext &ec) const {
    auto it = handlers_.find(op.getName().getStringRef());
    if (it == handlers_.end())
      return std::nullopt;
    return it->second(op, ec);
  }

  std::vector<std::string> supportedOps() const;

private:
  SMTOpRegistry();
  llvm::StringMap<SMTHandler> handlers_;
  llvm::StringSet<> terminators_;
};

void registerArithIntSMTOps(SMTOpRegistry &reg);
void registerArithFpSMTOps(SMTOpRegistry &reg);
void registerArithCastSMTOps(SMTOpRegistry &reg);
void registerMathSMTOps(SMTOpRegistry &reg);
void registerTritonElemSMTOps(SMTOpRegistry &reg);
void registerTritonShapeSMTOps(SMTOpRegistry &reg);
void registerTritonReduceDotSMTOps(SMTOpRegistry &reg);
void registerTritonMemSMTOps(SMTOpRegistry &reg);
void registerTritonDescSMTOps(SMTOpRegistry &reg);
void registerGpuSMTOps(SMTOpRegistry &reg);
void registerNvidiaAsyncSMTOps(SMTOpRegistry &reg);
void registerControlFlowSMTOps(SMTOpRegistry &reg);

} // namespace veriton
