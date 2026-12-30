#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

#include <cstring>
#include <string>
#include <vector>

int veritonTvMain(int argc, char **argv);
int veritonExecMain(int argc, char **argv);
int veritonEvalMain(int argc, char **argv);

namespace veriton_web {

llvm::cl::SubCommand &tvSubCommand() {
  static llvm::cl::SubCommand sub("veriton-tv",
                                  "Veriton: Z3 SMT Translation Validator for Triton MLIR");
  return sub;
}

llvm::cl::SubCommand &execSubCommand() {
  static llvm::cl::SubCommand sub(
      "veriton-exec", "Veriton-Exec: Z3 Symbolic Single-Function Executor for Triton MLIR");
  return sub;
}

llvm::cl::SubCommand &evalSubCommand() {
  static llvm::cl::SubCommand sub("veriton-eval",
                                  "Veriton-Eval: Zero-Z3 Concrete MLIR Evaluator for Triton");
  return sub;
}

} // namespace veriton_web

static void attachVersionOption(llvm::cl::SubCommand &sub) {
  auto &topOpts = llvm::cl::getRegisteredOptions(llvm::cl::SubCommand::getTopLevel());
  auto it = topOpts.find("version");
  if (it == topOpts.end())
    return;
  auto &subOpts = llvm::cl::getRegisteredOptions(sub);
  if (!subOpts.count("version")) {
    it->second->addSubCommand(sub);
    subOpts["version"] = it->second;
  }
}

static int dispatchTool(const std::string &tool, int argc, char **argv, int firstArg) {
  std::vector<std::string> storage;
  storage.reserve(static_cast<size_t>(argc - firstArg) + 2);
  storage.push_back("veriton");
  storage.push_back(tool);
  for (int i = firstArg; i < argc; ++i)
    storage.emplace_back(argv[i]);

  std::vector<char *> ptrs;
  ptrs.reserve(storage.size() + 1);
  for (std::string &s : storage)
    ptrs.push_back(s.data());
  ptrs.push_back(nullptr);

  int subArgc = static_cast<int>(storage.size());
  if (tool == "veriton-tv") {
    attachVersionOption(veriton_web::tvSubCommand());
    return veritonTvMain(subArgc, ptrs.data());
  }
  if (tool == "veriton-exec") {
    attachVersionOption(veriton_web::execSubCommand());
    return veritonExecMain(subArgc, ptrs.data());
  }
  if (tool == "veriton-eval") {
    attachVersionOption(veriton_web::evalSubCommand());
    return veritonEvalMain(subArgc, ptrs.data());
  }

  llvm::errs() << "VERITON_ERROR: unknown tool '" << tool
               << "' (expected veriton-tv, veriton-exec, or veriton-eval)\n";
  return 2;
}

int main(int argc, char **argv) {
  static bool alreadyInvoked = false;
  if (alreadyInvoked) {
    llvm::errs() << "VERITON_ERROR: veriton.wasm instance is single-use; instantiate a fresh "
                    "module per callMain()\n";
    return 2;
  }
  alreadyInvoked = true;
  if (argc >= 2) {
    const char *sub = argv[1];
    if (std::strcmp(sub, "veriton-tv") == 0 || std::strcmp(sub, "veriton-exec") == 0 ||
        std::strcmp(sub, "veriton-eval") == 0) {
      return dispatchTool(sub, argc, argv, 2);
    }
  }
  return dispatchTool("veriton-tv", argc, argv, 1);
}
