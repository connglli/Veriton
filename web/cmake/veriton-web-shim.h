#pragma once

// WebAssembly multicall shim: scopes each tool's static llvm::cl::opt instances
// to a dedicated SubCommand so veriton-tv, veriton-exec, and veriton-eval can
// live inside a single veriton.wasm binary without editing native tool sources.

#include "veriton/Common.h"
#include "veriton/Eval.h"
#include "veriton/Verifier.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"

namespace veriton_web {
llvm::cl::SubCommand &tvSubCommand();
llvm::cl::SubCommand &execSubCommand();
llvm::cl::SubCommand &evalSubCommand();
} // namespace veriton_web

#if defined(VERITON_WEB_TOOL_TV)
#define VERITON_WEB_SUBCMD() ::veriton_web::tvSubCommand()
#define main veritonTvMain
#elif defined(VERITON_WEB_TOOL_EXEC)
#define VERITON_WEB_SUBCMD() ::veriton_web::execSubCommand()
#define main veritonExecMain
#elif defined(VERITON_WEB_TOOL_EVAL)
#define VERITON_WEB_SUBCMD() ::veriton_web::evalSubCommand()
#define main veritonEvalMain
#endif

#ifdef VERITON_WEB_SUBCMD
#define cat(CAT) cat(CAT), llvm::cl::sub(VERITON_WEB_SUBCMD())
#define HideUnrelatedOptions(CAT) HideUnrelatedOptions(CAT, VERITON_WEB_SUBCMD())
#endif
