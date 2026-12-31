#pragma once

#include "EvalDetail.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"

#include <cassert>
#include <optional>
#include <string>
#include <vector>

namespace veriton {

// Primary template specialized per MLIR operation type:
//   template <> struct OpEval<mlir::arith::AddIOp> {
//     static bool eval(mlir::arith::AddIOp op, EvalContext &ec);
//   };
template <typename OpT> struct OpEval;

using EvalHandler = bool (*)(mlir::Operation &op, EvalContext &ec);

class EvalOpRegistry {
public:
  static const EvalOpRegistry &instance();

  template <typename OpT> void add() {
    llvm::StringRef name = OpT::getOperationName();
    assert(!handlers_.count(name) && "Duplicate Eval op registration");
    handlers_[name] = [](mlir::Operation &op, EvalContext &ec) {
      return OpEval<OpT>::eval(mlir::cast<OpT>(op), ec);
    };
  }

  void addNamed(llvm::StringRef opName, EvalHandler fn) {
    assert(!handlers_.count(opName) && "Duplicate named Eval op registration");
    handlers_[opName] = fn;
  }

  template <typename OpT> void addTerminator() { terminators_.insert(OpT::getOperationName()); }

  std::optional<bool> dispatch(mlir::Operation &op, EvalContext &ec) const {
    auto it = handlers_.find(op.getName().getStringRef());
    if (it == handlers_.end())
      return std::nullopt;
    return it->second(op, ec);
  }

  std::vector<std::string> supportedOps() const;

private:
  EvalOpRegistry();
  llvm::StringMap<EvalHandler> handlers_;
  llvm::StringSet<> terminators_;
};

void registerArithIntEvalOps(EvalOpRegistry &reg);
void registerArithFpCastEvalOps(EvalOpRegistry &reg);
void registerMathEvalOps(EvalOpRegistry &reg);
void registerTritonElemShapeEvalOps(EvalOpRegistry &reg);
void registerTritonReduceDotEvalOps(EvalOpRegistry &reg);
void registerTritonMemDescEvalOps(EvalOpRegistry &reg);
void registerGpuEvalOps(EvalOpRegistry &reg);
void registerNvidiaAsyncEvalOps(EvalOpRegistry &reg);
void registerControlFlowEvalOps(EvalOpRegistry &reg);

} // namespace veriton
