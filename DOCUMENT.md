# Veriton Technical Reference

This document details the exact IR coverage, semantic model, and limitations of **`veriton-tv`** (Z3 SMT translation validator), **`veriton-exec`** (Z3 SMT symbolic single-function executor), and **`veriton-eval`** (zero-Z3 concrete MLIR evaluator).

---

## 1. Semantic Model

### Refinement (`src => tgt`)
`veriton-tv` proves Alive2-style refinement across all non-poison inputs and initial global memory bytes (or symbolic poison inputs/memory when `--allow-poison-input` is set):
1. **Undefined Behavior (UB)**: If `src` does not trigger UB, `tgt` must not trigger UB (including strengthening parameter `tt.divisibility` preconditions on `tgt`).
2. **Return Values**: Poison refinement is checked before value equality: for every element where `src` is non-poison, `tgt` must be non-poison and bit-equal (IEEE-754 bitwise equality for floats, with all NaN encodings treated as equivalent and `fastmath<nsz>` zero-sign flexibility honored).
3. **Global Memory**: For every byte address accessed by either side where `src` holds a non-poison byte, `tgt` must hold a non-poison equal byte (preserving exact NaN payload bits across `tt.load`, `tt.store`, and `bitcast`). `veriton-eval` additionally flags any global address read or written by `tgt` that was never accessed by `src` (speculative OOB access).

### Poison & Undefined Behavior
- **Poison**: `ub.poison`, `arith.addi`/`subi`/`muli`/`shli`/`trunci` with `nsw`/`nuw` overflow, `arith.extui`/`uitofp` with `nneg`, `arith.divsi`/`divui`/`shrsi`/`shrui` with `exact`, shift amount `>= bitwidth`, `nnan`/`ninf` fast-math violations across `arith`/`math` FP ops, `fptosi`/`fptoui` whose RTZ-truncated value falls outside the target integer range, masked-off `tt.load` without `other`, out-of-bounds `tt.gather`, and uninitialized SMEM/TMEM reads.
- **Immediate UB**: `divsi`/`remsi`/`ceildivsi`/`floordivsi` with divisor `0`, `poison`, or `INT_MIN / -1`; `divui`/`remui`/`ceildivui` with divisor `0` or `poison`; branching (`scf.if`, `scf.for`, `scf.while`, `cf.cond_br`) on poison; poison pointer/mask/predicate on memory or MMA ops; failed `tt.assert` or `llvm.intr.assume`; out-of-bounds global memory reads/writes (`validRead`/`validWrite`); SMEM/TMEM **use-after-free** and **double-free** (`ttg.local_dealloc`); and reading/writing/deallocating SMEM while an uncommitted or unwaited `ttg.async_copy_global_to_local` targets the buffer.

### Bounded Loop Unrolling
`scf.for`, `scf.while`, and multi-block CFGs are unrolled up to `--unroll=N`. Both `veriton-tv` and `veriton-eval` track a `#sink`-safe unroll-bound guard (`hitUnrollBound`), constraining Z3 strictly to executions that terminate within `N` iterations on *both* `src` and `tgt` so truncated loops never produce false positives. Constant-bound `scf.for` loops unroll directly without symbolic guard overhead.

### Symbolic Single-Function Execution (`veriton-exec`)
Given a single function (optionally constrained with `--arg=<idx>=<val>`), `veriton-exec` shares `veriton-tv`'s Z3 symbolic semantics and checks:
- Whether any defined (non-UB) execution exists within `--unroll=N` (printing a sample witness execution).
- Whether UB is reachable on any input (printing a concrete UB counterexample; failing if always-UB or `--check-ub` is set).
- Whether any defined execution returns `poison` (printing a concrete counterexample; failing if `--check-poison` is set).

### `AxisInfo` Verification (`--check-axis-info`)
Runs Triton's `ModuleAxisInfoAnalysis` on the module and checks every integer, index, and pointer SSA value against its claimed:
- `constantValue`
- `contiguity` (scaled by pointee byte width for pointers)
- `divisibility` (in **bytes** for pointers, matching Triton's `AxisInfo` contract)
- `constancy`

Scalar function argument `tt.divisibility` attributes and `0 <= pid < num_progs` are assumed as preconditions.

---

## 2. Supported Types

| Category | Supported |
|---|---|
| Integers | Signless integers `i1` .. `i64`, `index` (64-bit) |
| Floats | `f16`, `bf16`, `f32`, `f64`, `f8E5M2` (exact IEEE-754 via Z3 FP / `llvm::APFloat`) |
| Pointers | `!tt.ptr<T>` (64-bit byte-addressed) |
| Tensors | Ranked static `tensor<D0x...xT>` with any TritonGPU encoding (layout-agnostic logical element semantics) |
| Descriptors & Tokens | `!ttg.memdesc<...>` (allocated inside functions via `local_alloc`/`tmem_alloc`), `!ttg.async.token`, `!amdg.buffer_desc<T>` |

---

## 3. Supported Operations (Parity Across `veriton-tv`, `veriton-exec`, and `veriton-eval`)

| Dialect | Operations |
|---|---|
| **`arith`** | `constant`, `addi`, `subi`, `muli` (`nsw`/`nuw`), `divsi` (`exact`), `remsi`, `divui` (`exact`), `remui`, `ceildivui`, `ceildivsi`, `floordivsi`, `andi`, `ori`, `xori`, `shli` (`nsw`/`nuw`), `shrsi` (`exact`), `shrui` (`exact`), `minsi`, `maxsi`, `minui`, `maxui`, `addf`, `subf`, `mulf`, `divf`, `remf` (C `fmod`), `negf`, `minimumf`, `maximumf`, `minnumf`, `maxnumf` (`nnan`/`ninf`/`nsz`), `cmpi`, `cmpf`, `select`, `extui` (`nneg`), `extsi`, `trunci` (`nsw`/`nuw`), `index_cast`, `index_castui`, `bitcast`, `extf`, `truncf`, `sitofp`, `uitofp` (`nneg`), `fptosi`, `fptoui` |
| **`math`** | `absi`, `absf`, `fma`, `sqrt`, `floor`, `ceil`, `trunc`, `round`, `roundeven`, `copysign`, `ctlz`, `cttz`, `ctpop`; transcendentals `exp`, `exp2`, `log`, `log2`, `sin`, `cos`, `rsqrt`, `erf`, `tanh` (modeled as pure uninterpreted functions in `veriton-tv`, native `std::` IEEE calls in `veriton-eval`) |
| **`ub` / `llvm`** | `ub.poison`, `llvm.intr.assume` |
| **`scf` / `cf` / `func`** | `scf.if`, `scf.for` (signed and `unsigned`), `scf.while`, `scf.yield`, `scf.condition`, `cf.br`, `cf.cond_br`, `func.func`, `func.return` |
| **`tt` (Triton)** | `func`, `return`, `int_to_ptr`, `ptr_to_int`, `addptr`, `bitcast`, `fp_to_fp` (RNE/RTZ), `mulhiui`, `precise_divf`, `precise_sqrt`, `clampf` (`NONE`/`ALL`), `make_range`, `splat`, `unsplat`, `expand_dims`, `broadcast`, `reshape`, `trans`, `join`, `split`, `cat`, `gather`, `histogram`, `dot` (IEEE), `reduce`, `scan` (forward & reverse), `load`, `store`, `atomic_store`, `atomic_rmw` (`add`, `fadd`, `and`, `or`, `xor`, `xchg`, `max`, `min`, `umax`, `umin`), `get_program_id`, `get_num_programs`, `assert`, `extern_elementwise` |
| **`ttg` / `gluon`** | `ttg.convert_layout`, `gluon.convert_layout`, `builtin.unrealized_conversion_cast`, `local_alloc`, `local_dealloc` (liveness + UAF/double-free), `local_load`, `local_store`, `memdesc_index`, `memdesc_subslice`, `memdesc_trans`, `async_copy_global_to_local`, `async_commit_group`, `async_wait`, `barrier` |
| **`ttng` (NVIDIA Blackwell)** | `tmem_alloc`, `tmem_load` (including optional `redOp` `MIN`/`MAX` with `abs`/`NaN`), `tmem_store` (predicated), `tmem_subslice`, `tc_gen5_mma` (predicated, `useD`, signed/unsigned int & FP), `tmem_wait` |
| **`amdg` (AMDGPU)** | `make_buffer_desc`, `buffer_load`, `buffer_store` (32-bit modular byte offset + 64-bit unsigned `<= num_records` check with `2^31 - 2` default bound and OOB-to-0 / drop-store semantics) |

---

## 4. Unsupported Features & Known Limitations

To avoid false positives, Veriton reports `UNKNOWN` or `VERITON_ERROR` / `EVAL_UNSUPPORTED` on the following:

- **Parallel concurrency & barriers**: Execution uses single-CTA, single-warp sequential semantics. `ttg.barrier` and `ttng.tmem_wait` are treated as no-ops; multi-warp/multi-CTA barrier races, `ttng.init_barrier`/`wait_barrier`/`arrive_barrier`, `ttg.warp_specialize`, and cluster DSMEM fences are not modeled.
- **Approximations returning `UNKNOWN` in `veriton-tv`**:
  - Fast-math flags `reassoc`, `arcp`, `afn`
  - Non-IEEE `tt.dot` precisions (`tf32`, `tf32x3`, `bf16x3`)
  - `tt.reshape` with `allow_reorder = true`
  - Non-uniform `ttng.tc_gen5_mma` with `M * N * K > 2048` (uniform/splat rows & cols use exact CSE with zero approximation regardless of size)
- **Unsupported types & operands**:
  - Function parameters of type `!ttg.memdesc<...>`, `!tt.tensordesc<...>`, or `!amdg.buffer_desc<...>`
  - Floating-point formats `f8E4M3FN`, `f8E4M3FNUZ`, `f8E8M0FNU`, `f4E2M1FN`, and dynamic-shaped tensors
  - `!ttg.async.token` linearity/ordering invariants are not enforced on TMEM ops
- **Unsupported dialects & ops**:
  - TMA / tensor descriptor ops (`tt.make_tensor_descriptor`, `tt.descriptor_load`/`store`, `ttng.async_tma_*`)
  - Warp-group MMA (`ttng.warp_group_dot`, `ttng.tc_gen5_mma_scaled`), `ttg.fp4_to_fp`, `tt.dot_scaled`
  - Interprocedural `tt.call` / `func.call` execution (in `--check-axis-info`, each defined function is checked individually)
  - Lowered LLVM/NVVM/ROCDL dialect ops (except `llvm.intr.assume`)
- **Unbounded loops**: Counterexamples requiring more than `--unroll=N` iterations are excluded; increase `--unroll` when testing deeper loops.
