# Veriton Technical Reference

This document details the IR coverage, semantic model, architecture, SMT solver optimizations, and limitations of **`veriton-tv`** (Z3 SMT translation validator), **`veriton-exec`** (Z3 SMT symbolic single-function executor), and **`veriton-eval`** (zero-Z3 concrete MLIR evaluator).

---

## 1. Semantic Model

### Refinement (`src => tgt`)
`veriton-tv` proves Alive2-style refinement across all non-poison inputs and initial global memory bytes (or symbolic poison inputs/memory when `--allow-poison-input` is set):
1. **Undefined Behavior (UB)**: If `src` does not trigger UB, `tgt` must not trigger UB (including strengthening scalar or tensor `tt.divisibility`, `tt.contiguity`, or `tt.constancy` parameter hints on `tgt`, as well as callee parameter hints enforced at `tt.call` / `func.call` call sites).
2. **Return Values**: Poison refinement is checked before value equality: for every element where `src` is non-poison, `tgt` must be non-poison and bit-equal (IEEE-754 bitwise equality for floats, with all NaN encodings treated as equivalent on returns and `fastmath<nsz>` zero-sign flexibility honored on returns and `minnumf`/`maxnumf`/`minimumf`/`maximumf`; sign-observable `nsz` consumers such as `divf`, `copysign`, `bitcast`, memory stores, `clampf`, `math` transcendentals, `fma`, `extern_elementwise`, `dot`, FP atomics, TMEM reductions, `tc_gen5_mma`, or downstream `addf`/`subf`/`remf` conservatively report `UNKNOWN`). Return refinement also validates `!tt.tensordesc` and `!amdg.buffer_desc` descriptors across SMT, concrete precheck, and `veriton-eval`. Multi-lane counterexamples report the exact first semantically mismatching tensor coordinate (`mismatch_lane`).
3. **Global Memory** (disableable with `--no-check-memory`): For every byte address accessed by either side where `src` holds a non-poison byte, `tgt` must hold a non-poison equal byte. Exact NaN payload bits are preserved through `tt.load`, `tt.store`, `bitcast`, `arith.negf`, `math.absf`, and `math.copysign`, while arithmetic FP ops canonicalize NaN outputs (matching GPU/LLVM semantics). `veriton-eval` additionally flags any global address read or written by `tgt` that was never accessed by `src` (speculative OOB access).
4. **Volatile Accesses**: Volatile `tt.load` (`isVolatile = true`) reads from an unconstrained per-byte-width symbolic array (`vol_read_b<nbytes>[seq]`, preventing load forwarding/CSE across distinct volatile reads while keeping bitcasted widths sound) and enforces ordered volatile access trace refinement (`active`, `addr`, `nbytes`) between `src` and `tgt` via linear symbolic-probe replay.

### Poison & Undefined Behavior
- **Poison**: `ub.poison`, `arith.addi`/`subi`/`muli`/`shli`/`trunci` with `nsw`/`nuw` overflow, `arith.extui`/`uitofp` with `nneg`, `arith.divsi`/`divui`/`shrsi`/`shrui` with `exact`, shift amount `>= bitwidth`, `nnan`/`ninf` fast-math violations across `arith`/`math` FP ops (including `arith.cmpf`, `math.fma`, `math.sqrt`, rounding ops, `math.copysign`, all 9 `math` transcendentals, and `arith.extf`/`truncf`), `fptosi`/`fptoui` whose RTZ-truncated value falls outside the target integer range, masked-off `tt.load`/`tt.atomic_load`/`tt.atomic_rmw` without `other`, out-of-bounds `tt.gather`, out-of-bounds `memdesc_subslice`/`tmem_subslice` reads (while out-of-bounds writes to those views are no-ops), and uninitialized SMEM/TMEM reads.
- **Immediate UB**: `divsi`/`remsi`/`ceildivsi`/`floordivsi` with divisor `0`, `poison`, or `INT_MIN / -1` (exact for arbitrary bitwidths including `> 64`-bit integers, and including `poison / -1` in both SMT and `veriton-eval`); `divui`/`remui`/`ceildivui` with divisor `0` or `poison`; branching (`scf.if`, `scf.for`, `scf.while`, `cf.cond_br`) on poison; `scf.for` non-positive step (`step <= 0` signed, `step == 0` unsigned) or induction-variable increment overflow (`LB + n*Step` outside the IV type, per MLIR `SCFOps.td`); poison pointer/mask/predicate/descriptor-index on memory, atomic, descriptor, barrier, or MMA ops (while `ttg.memdesc_index` propagates view poison lazily until dereference or deallocation); failed `tt.assert` or `llvm.intr.assume`; out-of-bounds global memory reads/writes (`validRead`/`validWrite`, including unconditional write-validity checks on `tt.atomic_cas`); SMEM/TMEM **use-after-free** and **double-free** (`ttg.local_dealloc`); intra-CTA async data races (RAW/WAR/WAW hazards across `cp.async`, TMA loads/stores including `read_only` global hazards and TMA load global WAR hazards, async WGMMA SMEM/register hazards, and async TCGen5 SMEM/TMEM hazards); and mbarrier lifecycle/protocol violations (double init, uninitialized use, invalidating with pending ops, live-mbarrier generic SMEM clobbering, arrival/tx-count underflow or overflow, invalid parity `> 1`, waiting before phase 0 completes, or waiting on an incomplete phase).

### Bounded Loop Unrolling & Calls
- `scf.for`, `scf.while`, and multi-block CFGs are unrolled up to `--unroll=N`, with independent `--src-unroll` / `--tgt-unroll` overrides for verifying loop unrolling/peeling/splitting transformations. Constant `scf.if` conditions and unreachable `scf.execute_region` / call paths are short-circuited directly.
- Both `veriton-tv` and `veriton-eval` track a `#sink`-safe unroll-bound guard (`hitUnrollBound`) gated by `!ub` and branch condition definedness, constraining Z3 strictly to executions that terminate within the unroll bound on *both* `src` and `tgt` so truncated loops never mask earlier UB or produce false positives. If every defined execution hits the unroll bound (making all checks vacuous), `veriton-tv` and `--check-axis-info` conservatively return `UNKNOWN`. Constant-bound `scf.for` loops unroll directly without symbolic guard overhead while enforcing the same positive-step and IV increment no-overflow UB rules as the symbolic path.
- Intra-module `tt.call` and `func.call` execute callees up to a bounded recursion depth (`max(8, --unroll)`) with transitive global-memory analysis, transitive grid precondition collection (`get_program_id` / `get_num_programs`), call-site parameter hint enforcement, and sound 64-bit pointer widths across interprocedural calls.

### Symbolic Single-Function Execution (`veriton-exec`)
Given a single function (optionally constrained with `--arg=<idx>=<val>`, supporting exact `APFloat` round-to-nearest-even literals, arbitrary-width signed/unsigned integers, hex bit-patterns including exact NaN payloads and `f8E4M3FN` `0x7f`/`0xff`, SMT-LIB witness tokens, tensor lists `[...]`, and `poison` with `--allow-poison-input`), `veriton-exec` shares `veriton-tv`'s Z3 symbolic semantics and checks:
- Whether any defined (non-UB) execution exists within `--unroll=N` (printing a sample witness execution, with `--cex-full` for full multi-lane tensors).
- Whether UB is reachable on any input (printing a concrete UB counterexample; failing if always-UB or `--check-ub` is set).
- Whether any defined execution returns `poison` (printing a concrete counterexample; failing if `--check-poison` is set).

### `AxisInfo` Verification (`--check-axis-info`)
Snapshots original parameter attributes and restores them immediately after `ModuleAxisInfoAnalysis` (before symbolic or concrete execution, since Triton's interprocedural analysis mutates callee attributes in place). Checks every reachable integer, index, pointer, and floating-point SSA value across both straight-line code and structured control flow (`scf.if`, `scf.for`, `scf.while`, `scf.execute_region`, `tt.reduce`, `tt.scan`, and intra-module calls), guarded by its reachability condition, against its claimed `constantValue` (including `> 64`-bit integers), `contiguity` (scaled by pointee byte width for pointers), `divisibility` (in **bytes** for pointers), and `constancy` (including float constancy). Called private callees are verified in-context through their callers rather than standalone; `--func` restricts verification to a named function. Timeouts or approximations conservatively report `UNKNOWN`, and `veriton-eval --check-axis-info` exits `3` on UB or `2` on unroll-bound truncation.

---

## 2. Supported Types

| Category | Supported |
|---|---|
| Integers | Signless integers `i1` .. `i256+` in Z3 (`i1` .. `i64` in `veriton-eval`), `index` (64-bit) |
| Floats | `f16`, `bf16`, `f32`, `f64`, `f8E5M2` (exact IEEE-754 via Z3 FP / `llvm::APFloat`), and OCP FP8 `f8E4M3FN` (bit-exact `bv(8)` encoding in Z3 matching `llvm::APFloat::Float8E4M3FN()` RTNE semantics: no infinities, max finite `±448.0`, NaN `0x7F`/`0xFF`, single-rounding conversions across all 5 IEEE rounding modes, with `tt.fp_to_fp` RTZ saturating to `±448.0` like PTX `satfinite`) |
| Pointers | `!tt.ptr<T>` (64-bit byte-addressed, compacted automatically when non-escaping) |
| Tensors | Ranked static `tensor<D0x...xT>` with any TritonGPU encoding (layout-agnostic logical element semantics) |
| Descriptors & Tokens | `!tt.tensordesc<...>` (both constructed via `make_tensor_descriptor` and as function parameters), `!ttg.memdesc<...>` (allocated inside functions via `local_alloc`/`tmem_alloc`), `!ttg.async.token`, `!amdg.buffer_desc<T>` |

---

## 3. Supported Operations (164 Ops, Exact Parity Across `veriton-tv`, `veriton-exec`, and `veriton-eval`)

Function containers `tt.func` and `func.func` are supported. The live list of 164 registered instruction operations is derived automatically from `SMTOpRegistry` and `EvalOpRegistry` (`veriton-tv --list-ops` / `veriton-eval --list-ops`, or `veriton-tv --json --list-ops`; `--json` is supported by `veriton-tv` only):

| Dialect | Operations |
|---|---|
| **`arith`** | `constant`, `addi`, `subi`, `muli` (`nsw`/`nuw`), `divsi` (`exact`), `remsi`, `divui` (`exact`), `remui`, `ceildivui`, `ceildivsi`, `floordivsi`, `andi`, `ori`, `xori`, `shli` (`nsw`/`nuw`), `shrsi` (`exact`), `shrui` (`exact`), `minsi`, `maxsi`, `minui`, `maxui`, `addf`, `subf`, `mulf`, `divf`, `remf` (C `fmod`), `negf`, `minimumf`, `maximumf`, `minnumf`, `maxnumf` (`nnan`/`ninf`/`nsz`), `cmpi`, `cmpf`, `select`, `extui` (`nneg`), `extsi`, `trunci` (`nsw`/`nuw`), `index_cast`, `index_castui`, `bitcast`, `extf`, `truncf`, `sitofp`, `uitofp` (`nneg`), `fptosi`, `fptoui` |
| **`math`** | `absi`, `absf`, `fma` (all IEEE rounding modes + fast-math flags), `sqrt`, `floor`, `ceil`, `trunc`, `round`, `roundeven`, `copysign`, `ctlz`, `cttz`, `ctpop`; transcendentals `exp`, `exp2`, `log`, `log2`, `sin`, `cos`, `rsqrt`, `erf`, `tanh` (pure uninterpreted functions in SMT, native IEEE in `veriton-eval`) |
| **`ub` / `llvm`** | `ub.poison`, `llvm.intr.assume` |
| **`scf` / `cf` / `func`** | `scf.if`, `scf.for` (signed and `unsigned`), `scf.while`, `scf.execute_region`, `scf.yield`, `scf.condition`, `cf.br`, `cf.cond_br`, `func.call`, `func.return` |
| **`tt` (Triton)** | `call`, `return`, `annotate`, `int_to_ptr`, `ptr_to_int`, `addptr`, `bitcast`, `fp_to_fp` (RNE/RTZ), `clmul`, `mulhiui`, `precise_divf`, `precise_sqrt`, `clampf` (`NONE`/`ALL`), `make_range`, `splat`, `unsplat`, `expand_dims`, `broadcast`, `reshape`, `trans`, `join`, `split`, `cat`, `gather`, `histogram`, `dot` (IEEE, including `f8E4M3FN`), `reduce`, `reduce.return`, `scan` (forward & reverse), `scan.return`, `load` (regular & `isVolatile`), `store`, `atomic_load`, `atomic_store`, `atomic_rmw` (`add`, `fadd`, `and`, `or`, `xor`, `xchg`, `max`, `min`, `umax`, `umin`), `atomic_cas`, `make_tensor_descriptor` (`PAD_ZERO` / `PAD_NAN`), `descriptor_load`, `descriptor_store`, `descriptor_gather`, `descriptor_scatter`, `get_program_id`, `get_num_programs`, `assert`, `extern_elementwise` (`pure = true`) |
| **`ttg` / `gluon`** | `ttg.convert_layout`, `gluon.convert_layout`, `builtin.unrealized_conversion_cast`, `local_alloc`, `local_dealloc` (liveness + UAF/double-free), `local_load`, `local_store`, `memdesc_index`, `memdesc_subslice`, `memdesc_trans`, `memdesc_reshape`, `async_copy_global_to_local`, `async_commit_group`, `async_wait`, `barrier` |
| **`ttng` (NVIDIA Hopper / Blackwell)** | `tmem_alloc`, `tmem_load` (including optional FP and integer `redOp` `MIN`/`MAX` with `abs`/`NaN`), `tmem_store` (predicated), `tmem_subslice`, `tmem_wait`, `init_barrier`, `inval_barrier`, `barrier_expect`, `arrive_barrier`, `wait_barrier`, `async_copy_mbarrier_arrive` (default and `noIncrement`), `async_tma_copy_global_to_local`, `async_tma_copy_local_to_global`, `async_tma_store_wait` (`read_only` & full), `fence_async_shared`, `fence_mbarrier_init_release_cluster`, `warp_group_dot` (sync & `isAsync`, SMEM/register `a`, `useC`), `warp_group_dot_wait` (`warpGroupLocal` + `ttg.barrier local` SMEM release), `tc_gen5_mma` (sync & `is_async` with pipelined TMEM reads and inline `barriers`/`barrier_preds`, predicated, `useD`, signed/unsigned int, IEEE FP, and explicit `a_type`/`b_type` FP8 on `i8` memdescs), `tc_gen5_commit` (FIFO commit ordering), `tc_gen5_fence` |
| **`amdg` (AMDGPU)** | `make_buffer_desc`, `buffer_load`, `buffer_store` (32-bit modular byte offset + 64-bit unsigned `<= num_records` check with `2^31 - 2` default bound and OOB-to-0 / drop-store semantics) |

---

## 4. Architecture & SMT Optimizations

- **Modular layout**:
  - `include/veriton/` — public headers (`Common.h`, `Z3Wrap.h`, `Memory.h`, `Semantics.h`, `Verifier.h`, `Eval.h`).
  - `lib/Common/` — shared zero-Z3 MLIR parsing, pass pipeline runner, structural type checks, and CLI/JSON helpers.
  - `lib/SMT/` — Z3 wrapper with smart BV/bool folding (`Z3Wrap.cpp`) and bit-level known-bits analysis (`KnownBits.cpp`), adaptive tactic solver (`Solver.cpp`), bit-exact OCP FP8 `f8E4M3FN` arithmetic (`FP8E4M3FN.h`), multi-space memory & intra-CTA async model (`Memory.cpp`, `MemoryAnalysis.cpp`, `SharedMemory.cpp`, `NvidiaAsyncMemory.cpp`), SCF and multi-block CFG executors (`ControlFlow.cpp`, `CFGExecutor.cpp`), per-op `OpSMT<OpT>::toSMT` implementations in `lib/SMT/Ops/*.cpp` registered via `SMTOpRegistry` (`OpRegistry.h`), and verification entry points (`Verifier.cpp`, `AxisInfoVerifier.cpp`, `SingleExec.cpp`).
  - `lib/Eval/` — strictly zero-Z3 concrete evaluator (`EvalState.cpp`, `NvidiaAsyncState.cpp`, `EvalControlFlow.cpp`, `ConcretePrecheck.cpp`, and per-op `OpEval<OpT>::eval` in `lib/Eval/Ops/*.cpp` registered via `EvalOpRegistry`).
  - `tools/` — thin CLI entry points (`veriton-tv.cpp`, `veriton-exec.cpp`, `veriton-eval.cpp`, and `triton_exec.py` installed to `build/triton-exec`).
- **SMT encoding & solver techniques**:
  - **AST-level folding & known-bits analysis** (`Z3Wrap.cpp`, `KnownBits.cpp`): constant folding, identity elimination, bounded `and`/`or` term deduplication, `extract`/`concat` slicing, narrow `extract` over `bvadd`, `bvadd` reassociation & constant cancellation, and bounded bit-level known-bits simplification (`bvand`/`bvor`/`bvxor`/`bvadd`/symmetric pow2 `bvmul`/shifts/extracts/signed comparisons).
  - **Adaptive global memory & descriptor abstraction** (`Memory.cpp`, `MemoryAnalysis.cpp`, `TritonMemOps.cpp`, `TritonDescOps.cpp`): power-of-two slot granularity (`1`/`2`/`4`/`8` bytes), compact non-escaping pointer bitwidths (`12`–`48` bits, honoring scalar and array-typed `tt.divisibility` on pointer tensors and soundly widened to `64` bits across interprocedural calls), lazy FP raw-bits tracking (including `math.copysign`), dynamic compaction of active volatile loads, syntactic store-to-load forwarding preserved across pure `scf.if` merges, bounded pure-BV Check 3 store replay avoiding Z3 array theory whenever initial memory is unread, 1D descriptor coordinate hoisting, and `(ptr, mask, other)` lane-CSE in non-volatile `tt.load`.
  - **Tactic & query dispatch** (`Solver.cpp`, `Verifier.cpp`, `SingleExec.cpp`, `AxisInfoVerifier.cpp`): fresh scope-0 tactic solver per check via `reset()` (avoiding incremental-mode fallback and stale tactic state), bounded `ctx-simplify` on small `QF_BV`/`QF_FPBV` goals before bit-blasting, persistent memoized sound-for-UNSAT uninterpreted-function FP abstraction (`FPAbstractor` with pinned input ASTs) before exact `QF_FPBV` bit-blasting on both Check 2 (returns) and Check 3 (global memory), large-goal `smt`-first dispatch (`size > 2000`) + single-lane SAT probe for wide tensors, and optional zero-Z3 concrete refutation (`--concrete-precheck`).

---

## 5. Unsupported Features & Known Limitations

To avoid false positives, Veriton reports `UNKNOWN` or `VERITON_ERROR` / `EVAL_UNSUPPORTED` on the following:

- **Parallel concurrency & multi-CTA barriers**: Execution models a single CTA with intra-CTA async hazard/barrier tracking (`cp.async`, mbarriers, TMA, WGMMA, async TCGen5). Atomic `sem`/`scope` memory ordering, concurrent multi-CTA / inter-warp data races, `ttg.warp_specialize`, multi-CTA barriers (`ttg.num-ctas > 1`, `multicast`, `fromCTA`), and `sem = relaxed` mbarrier waits/arrivals are not modeled (returning `UNKNOWN` or unsupported).
- **Approximations returning `UNKNOWN` in `veriton-tv` (and `EVAL_APPROX` in `veriton-eval`)**:
  - Fast-math flags `reassoc`, `arcp`, `afn`, `contract`
  - Sign-observable `fastmath<nsz>` consumers (`divf`, `copysign`, `bitcast`, memory stores, `clampf`, `math` transcendentals, `fma`, `extern_elementwise`, `dot`, FP atomics, TMEM reductions, `warp_group_dot`, `tc_gen5_mma`, and downstream `addf`/`subf`/`remf` on `nsz` values)
  - Non-IEEE `tt.dot` / `ttng.warp_group_dot` precisions on `f32` inputs (`tf32`, `tf32x3`, `bf16x3`, `bf16x6`) and FP8 dots with `maxNumImpreciseAcc > 0`
  - `tt.reshape` with `allow_reorder = true`
  - Multi-CTA async ops (`ttg.num-ctas > 1`, multi-element barriers, `fromCTA`, `multicast`, `two_ctas`), `sem = relaxed` mbarriers, `wait_barrier` conditional phase, TMA `im2col`/`reportValidity`/`isVolatile`/packed FP4-FP6 encodings, `tc_gen5_commit {early_a_release}`, and `warp_group_dot`/`tc_gen5_mma` with `f32` TF32 inputs or non-uniform `M * N * K > 2048` (uniform/splat inputs use exact CSE with zero approximation regardless of size)
- **Unsupported types & operands**:
  - Function parameters of type `!ttg.memdesc<...>` or `!amdg.buffer_desc<...>`, non-tensor `ub.poison` (e.g., `!ttg.memdesc`), `--arg` pinning on `!tt.tensordesc<...>` parameters, `f8E4M3FN` `tc_gen5_mma` accumulators, and tensors exceeding `1,048,576` elements (`kMaxTensorElements`)
  - Floating-point formats `f8E4M3FNUZ`, `f8E8M0FNU`, `f4E2M1FN`, and dynamic-shaped tensors
  - Non-tensor `arith.select` on descriptors or tokens (scalar/tensor pointer select is supported)
  - `!ttg.async.token` linearity/ordering invariants are not enforced on TMEM ops
  - `ttg.memdesc_index` and `ttg.memdesc_reshape` on transposed or subsliced views
- **Unsupported dialects & ops**:
  - Impure `tt.extern_elementwise` (`pure = false`)
  - Asynchronous TMA gather/scatter/reduce (`ttng.async_tma_gather`, `async_tma_scatter`, `async_tma_reduce`), `tt.descriptor_reduce`, `ttg.memdesc_reinterpret`, `ttg.global_scratch_alloc`
  - Scaled MMA (`ttng.tc_gen5_mma_scaled`, `tt.dot_scaled`), `ttg.fp4_to_fp`
  - External/undefined function declarations (`tt.func private @ext(...)` and calls to undefined callees require an in-module definition)
  - Lowered LLVM/NVVM/ROCDL dialect ops (except `llvm.intr.assume`)
- **Unbounded loops & deep recursion**: Counterexamples requiring more than `--unroll=N` loop iterations or recursion depth `> max(8, --unroll)` are excluded; increase `--unroll` when testing deeper loops.
