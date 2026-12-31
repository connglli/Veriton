# Veriton's Memory Model for Triton

## 1. What Is a Memory Model?

A **memory model** is the formal set of rules defining:
1. **What memory looks like** (what address spaces exist and how bytes or elements are organized),
2. **What a pointer or descriptor is** (an integer byte address, a logical buffer view, or a bounds-checked descriptor), and
3. **What memory operations mean** (`tt.load`, `tt.store`, `tt.addptr`, `tt.atomic_*`, `tt.descriptor_*`, `ttg.local_*`, `ttg.async_*`, `ttng.tmem_*`, `ttng.*_barrier`, `ttng.async_tma_*`, `ttng.warp_group_dot*`, `ttng.tc_gen5_*`, `amdg.buffer_*`)—including when they return a value, yield `poison`, or trigger **Undefined Behavior (UB)**.

### Why Neither a Single Flat Array Nor a CPU Heap Model Fits Triton

Consider a short Triton GPU kernel mixing global memory (`!tt.ptr<f32>`) with on-chip shared memory (`!ttg.memdesc<...>`):

```mlir
tt.func @src(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>,
             %x: tensor<4xf32, #blocked>, %y: f32) -> (f32, f32) {
  %v0 = tt.load %p : !tt.ptr<f32>
  %smem = ttg.local_alloc : () -> !ttg.memdesc<4xf32, #shared, #smem, mutable>
  ttg.local_store %x, %smem : tensor<4xf32, #blocked> -> !ttg.memdesc<4xf32, #shared, #smem, mutable>
  %v1 = tt.load %p : !tt.ptr<f32>
  tt.store %q, %y : !tt.ptr<f32>
  %v2 = tt.load %p : !tt.ptr<f32>
  tt.return %v1, %v2 : f32, f32
}
```

Can an optimizer transform these memory operations?
- **Can `%v1` be replaced by `%v0`?** **Yes!** Even though `%smem` is written in between, shared memory (SMEM) and Tensor Memory (TMEM) are **disjoint on-chip address spaces** that can never alias a global pointer `%p` (and `%p` was already proven readable by `%v0`).
- **Can `%v2` be replaced by `%v0`?** **No!** In Triton's global address space, `%p` and `%q` are flat byte pointers with **no per-allocation provenance**—they may point to the exact same GPU global address unless constrained otherwise, so `tt.store %q, %y` may overwrite `*p` with `%y`.
- **What if an optimizer speculatively hoists a masked `tt.load` out of an `scf.if`?** **No!** Even if the loaded value is later discarded, reading an unpermitted global address triggers immediate UB.
- **What if `%smem` were filled by `ttg.async_copy_global_to_local` without a matching `ttg.async_wait`?** Reading, writing, or freeing `%smem` while an asynchronous copy to an overlapping slice is still in flight is **immediate UB**, even though the destination is a valid live SMEM buffer.

A CPU heap model like LLVM's (built around `alloca`/`malloc` blocks and pointer provenance) does not capture SMEM/TMEM views, TMA/AMDGPU descriptors, or asynchronous copy hazards; conversely, a single flat byte array cannot separate disjoint on-chip buffers from global memory or catch speculative out-of-bounds global accesses. Veriton's memory model makes these GPU rules mathematically exact so `veriton-tv`, `veriton-exec`, and `veriton-eval` can decide soundness.

---

## 2. Core Ideas of Veriton's Memory Model

Veriton models Triton under **single-CTA sequential semantics with intra-CTA asynchronous execution** built on four core ideas:

1. **Multi-space memory (Global + Disjoint Local SMEM/TMEM + Intra-CTA Async Queues)**:
   - **Global memory** is a flat, little-endian, byte-addressed space shared across `src` and `tgt`, tracking per-slot poison and separate read/write permissions.
   - **Local buffers (SMEM and TMEM)** are kernel-private logical buffers allocated via `ttg.local_alloc` or `ttng.tmem_alloc`. They never alias global memory or one another, start uninitialized (`poison`) unless seeded from a tensor, carry explicit liveness (catching use-after-free and double-free on `ttg.local_dealloc`), and are accessed solely through typed `!ttg.memdesc` views.
   - **Intra-CTA asynchronous engines (`cp.async`, `mbarrier`, Hopper TMA & WGMMA, Blackwell async TCGen5)**:
     - `cp.async` copies pass through a two-stage FIFO (`ttg.async_copy_global_to_local`, `async_commit_group`, `async_wait {num = N}`) and can also bind to logical mbarriers via `ttng.async_copy_mbarrier_arrive`.
     - Logical mbarriers (`ttng.init_barrier`, `inval_barrier`, `barrier_expect`, `arrive_barrier`, `wait_barrier`) track arrival counts, transaction byte counts, phase parity, and pending async reads/writes (TMA global-to-SMEM loads, `cp.async`, and Blackwell async `tc_gen5_mma` / `tc_gen5_commit`).
     - Async TMA stores (`ttng.async_tma_copy_local_to_global`, `async_tma_store_wait {pendings, read_only}`) track SMEM WAR hazards and pending global writes independently, draining remaining writes at top-level kernel exit.
     - Async WGMMA (`ttng.warp_group_dot`, `warp_group_dot_wait {pendings, warpGroupLocal}`) tracks both SMEM input WAR hazards (released by `ttg.barrier local` when `num-warps > 4`) and unwaited register-accumulator reads.
   - **Volatile reads & hardware descriptors** layer on top of global memory: volatile reads (`isVolatile = true`) cannot be CSE'd or forwarded and must match in active order, address, and width; `!tt.tensordesc` (TMA-style block/gather/scatter) and `!amdg.buffer_desc` (AMDGPU raw buffer) enforce hardware bounds checks with padding/zero-fill on out-of-bounds loads and drop-store semantics on out-of-bounds stores.
2. **Flat global pointers & parameter hints vs. typed local views**:
   - Global pointers (`!tt.ptr<T>`) are plain byte addresses without provenance tags: `tt.addptr`, `tt.bitcast`, `tt.ptr_to_int`, and `tt.int_to_ptr` operate directly on the address integer, and distinct pointer arguments may alias arbitrarily unless constrained by parameter attributes:
     - `tt.divisibility` on `!tt.ptr<T>` constrains the pointer's unsigned **byte address** divisibility;
     - `tt.contiguity` on a pointer tensor spaces consecutive lanes by `sizeof(T)` bytes (with matching non-poison bits);
     - `tt.constancy` constrains groups of lanes to hold equal values.
   - Attributes on `src` act as preconditions; strengthening any attribute on `tgt` adds a stricter precondition modeled as UB in `tgt` when violated.
   - Isolation between global memory and on-chip buffers comes from **space separation** (`!ttg.memdesc` views name an explicit buffer ID), not pointer provenance.
3. **Uninterpreted read/write permission maps (catching speculative OOB without block sizes)**:
   - Because global pointers have no per-object bounds, Veriton models global readability and writability with two independent, **universally quantified (uninterpreted)** permission maps shared between `src` and `tgt`.
   - Whenever `src` reads a slot `a` on a non-UB execution, `!src.ub` automatically forces `a` to be readable, permitting `tgt` to read `a` too. Conversely, if `tgt` reads any slot `b` that `src` never read—or writes any slot `src` never wrote, even a "no-op" store writing back the original value—the solver can mark `b` unpermitted and refute `tgt` with UB while `src` remains defined.
4. **Byte-level global storage with poison, exact NaN payloads, and `nsz` tracking**:
   - Global memory stores raw little-endian bytes (or wider aligned slots), so arbitrary type punning (`tt.store f32` → `tt.load i32`, partial overwrites, pointer stores) works naturally. Sub-byte and non-byte-multiple integers (such as `i1` or `i12`) are zero-extended to whole bytes on store and truncated to their low bits on load.
   - Every scalar lane carries a value, a non-poison bit, optional exact IEEE-754 bit patterns (preserving NaN payloads across `load`, `store`, `bitcast`, `arith.negf`, `math.absf`, and `math.copysign`, while arithmetic FP ops canonicalize NaNs to the GPU quiet NaN bit-pattern), and optional `fastmath<nsz>` zero-sign flexibility. Storing an `nsz`-ambiguous zero to **global memory** conservatively reports `UNKNOWN`, whereas **SMEM/TMEM buffers preserve it per element**.

To support fast refutation and differential testing, `veriton-eval` mirrors this exact same multi-space model concretely without Z3.

---

## 3. SMT Representation in Veriton

Before symbolic execution, `analyzeGlobalMem()` in `lib/SMT/MemoryAnalysis.cpp` inspects `src`, `tgt`, and all transitive in-module callees to choose the tightest sound global memory parameters (`GlobalMemConfig`), then builds Z3 terms over those widths.

### 3.1 Static Pre-Analysis (`lib/SMT/MemoryAnalysis.cpp`)

| Parameter | Domain | When Enabled / Soundness Conditions | Effect |
| :--- | :--- | :--- | :--- |
| `granularity` (`G`) | `{1, 2, 4, 8}` bytes (`granShift = log2(G)`) | Largest power-of-two GCD (capped at `8`) of **all global access widths and all `tt.addptr` pointee widths** (ensuring soundness across pointer bitcasts + byte `addptr`). Requires `!allowPoisonInput`, at least one scalar `!tt.ptr<T>` entry arg, no tensor-of-ptr or `!tt.tensordesc` entry args, and no pointer-fabricating ops (`int_to_ptr`, int-to-ptr bitcast, pointer loads, `extern_elementwise` returning a pointer). With `>= 2` scalar pointer args, also capped by the power-of-two GCD of their `tt.divisibility` hints. | Widens each global memory slot from 1 byte to `G` bytes (e.g., an `f32` or `f64` load becomes **1** array select instead of 4 or 8). |
| `ptrBits` (`K`) | `{12, 16, ..., 44}` (multiple of 4, `< 48`), else `64` | Compacts non-escaping pointers when `1 <= totalPtrElems <= 64`. Falls back to `64` on pointer escapes or unbounded offsets: `ptr_to_int`, `int_to_ptr`, int/ptr bitcast, pointer returns/loads/stores, `!tt.tensordesc`/`!amdg.buffer_desc`, calls, multi-block CFGs, unbounded `addptr` offsets, non-power-of-two or `>= 2^30` `tt.divisibility`, or `--arg`-pinned pointer args. | Shrinks pointer bitvectors and global array index widths from 64 bits to `K` bits for faster Z3 bit-blasting. |
| `trackFPRawBits` | `bool` | `true` iff any op observes raw FP bits (FP global stores, FP bitcasts, `math.copysign`, or float `tt.constancy` hints). | Omits exact NaN-payload bitvector tracking when no op can observe NaN bit patterns. |

### 3.2 `Elem` and Compact Pointer Bit Layout (`include/veriton/Memory.h`, `lib/SMT/VerifierDetail.h`)

Scalar types map to Z3 sorts via `mlirScalarToZ3Sort()`: integers `iN` → `bv(N)`, `index` → `bv(64)`, IEEE floats (`f16`, `bf16`, `f32`, `f64`, `f8E5M2`) → Z3 `FP(eb, sb)`, OCP `f8E4M3FN` → `bv(8)`, and `!tt.ptr<T>` → `bv(ptrBits)`. Every scalar lane is represented as `Elem { val, np, rawBits?, anyZero? }`.

When `analyzeGlobalMem()` picks a compact pointer width `K < 48`, `makeSymbolicArg()` builds each pointer argument with fixed guard bits at the top and baked alignment zeros at the bottom:

```text
Compact !tt.ptr<T> (K < 48):  [ 01 (2b) | freeBits (K - 2 - bakedDivBits) | 0...0 (bakedDivBits) ]
Global slot index (K - s b):  addr[ptrBits - 1 : granShift]   (where s = granShift = log2(G))
```

- **Why fix the top 2 bits to `01`?** `analyzeGlobalMem()` bounds the maximum cumulative byte displacement `R = maxFuncDisp + maxElemBytes` across all `tt.addptr` ops (scaled by loop unroll bounds) and `tt.contiguity` spans, then chooses the smallest 4-bit-aligned `K` satisfying `2^(K - 2) > max(4 * totalPtrElems * R + totalPtrElems * maxPtrDiv, 2 * R + 1)` (accepting compact mode iff `K < 48`). Placing every base pointer in `[2^(K-2), 2^(K-1))` guarantees sufficient headroom above and below so any valid aliasing or non-aliasing layout of all pointer inputs is representable without wrapping around `0` or `2^K`.
- **Why bake `bakedDivBits`?** For a scalar pointer argument with power-of-two `tt.divisibility = 2^d`, placing `d` constant zero bits in the LSBs enforces alignment by construction without explicit modulo preconditions (tensor pointer arguments emit explicit unsigned `isDivisibleBy` preconditions).

### 3.3 `GlobalMemEnv` and `MemoryState` (`include/veriton/Memory.h`, `lib/SMT/Memory.cpp`)

`GlobalMemEnv` is shared by `src` and `tgt` (with `slotSort = bv(ptrBits - granShift)` and `slotValSort = bv(8 * G)`):

| Field | SMT / C++ Type | Role |
| :--- | :--- | :--- |
| `initMem` | `Array(slotSort, slotValSort)` | Uninterpreted initial global memory (`init_mem`). |
| `initMemNp` | `Array(slotSort, Bool)` | Initial per-slot non-poison map (`init_mem_np`), or `constArray(true)` when `!allowPoisonInput`. |
| `validRead` / `validWrite` | `Array(slotSort, Bool)` | Independent uninterpreted slot-level read/write permissions (`valid_read`, `valid_write`). |
| `volatileReadArrs` | `map<nbytes, (Array(bv32, bv(8*n)), Array(bv32, Bool))>` | Lazily created uninterpreted arrays (`vol_read_b<nbytes>`) keyed by byte width, indexed by the active volatile sequence counter. |

`MemoryState` holds one execution's mutable memory state. Notice the **Lifecycle** split across control-flow branches: *snapshotted* fields are rolled back on `restore()` and merged via `mergeFromIf()`, while *accumulative* fields grow monotonically across sibling branches:

| Field | SMT / C++ Type | Lifecycle | Role |
| :--- | :--- | :--- | :--- |
| `mem_` / `memNp_` | `Array(slotSort, slotValSort)` / `Array(slotSort, Bool)` | Snapshotted | Current global memory contents and per-slot non-poison flags (`memNpAllTrue_` skips `memNp_` when all slots are known non-poison). |
| `recentStores_` / `memHistoryComplete_` | `vector<SlotStoreEntry>` (cap 64) / `bool` | Snapshotted | Recent slot stores tagged with `(baseAst, constOff)` for syntactic store-to-load forwarding and pure-BV Check 3 replay. |
| `smem_` | `map<int, SharedBuffer>` | Snapshotted | Kernel-private SMEM and TMEM logical buffers keyed by `bufId`. |
| `curAsyncGroup_` / `pendingAsyncGroups_` | `vector<PendingAsyncCopy>` / FIFO of groups | Snapshotted | Uncommitted `cp.async` copies and FIFO queue of committed copy groups awaiting `ttg.async_wait` (each carrying a monotonic `opId` shared with mbarrier tracking). |
| `mbarriers_` / `barrierPendingWrites_` / `barrierPendingReads_` | `map<MBarrierKey, MBarrierState>` / pending write & read logs | Snapshotted | Logical mbarrier state `(valid, initCount, arriveCount, expectedTx, issuedTx, phase, completedPhases)` and in-flight TMA / `cp.async` / TCGen5 operations attached to barriers. |
| `uncommittedTcGen5_` / `tcGen5Commits_` | pending TCGen5 op & FIFO commit cutoff logs | Snapshotted | Uncommitted Blackwell async `tc_gen5_mma` writes/SMEM reads and sequential FIFO commit cutoff records per barrier. |
| `pendingTmaStoreGroups_` / `pendingWgmmaGroups_` | back-aligned FIFO queues | Snapshotted | In-flight async TMA bulk stores (`readPending`, `writePending`) and async WGMMA ops (`smemReadPending`, `resultPending`). |
| `nextBufId_` / `nextAsyncOpId_` / `nextWgmmaId_` | `int` / `uint32_t` | Accumulative | Monotonic IDs so sibling branches never allocate colliding buffers or async op IDs. |
| `writtenAddrs_` | `vector<WrittenRange>` | Accumulative | Union of branch-guarded `(baseSlot, nSlots, active)` writes bounding Check 3. |
| `volatileEvents_` / `activeVolCount_` | `vector<VolatileEvent>` / `bv(32)` | Accumulative | Branch-guarded volatile load log `(active, addr, nbytes)` and symbolic active read count. |
| `hasReadInitMem_` | `bool` | Accumulative | Tracks whether any path read `init_mem` directly without forwarding. |

### 3.4 `MemDescVal`, `SharedBuffer`, and Adaptive Indexing (`include/veriton/Memory.h`, `lib/SMT/SharedMemory.cpp`)

A `!ttg.memdesc` SSA value is represented by a `MemDescVal`, describing a typed view onto one `SharedBuffer`:

| Field | C++ / SMT Type | Role |
| :--- | :--- | :--- |
| `bufId` | `int` | Target `SharedBuffer` ID in `smem_` (disjoint from global memory and all other buffers). |
| `shape` / `baseShape` | `SmallVector<int64_t, 4>` | Current view shape vs. underlying buffer shape (updated on `ttg.memdesc_reshape`). |
| `prefixIndices` | `vector<SymIdx>` | Leading indices peeled off by `ttg.memdesc_index` (e.g., pipeline stage index). |
| `subviewOffsets` | `vector<SymIdx>` | Per-dimension coordinate offsets accumulated by `ttg.memdesc_subslice` / `ttng.tmem_subslice`. |
| `perm` | `vector<int32_t>` | Dimension permutation accumulated by `ttg.memdesc_trans`. |
| `np` | `optional<Z3Expr>` | Lazy view non-poison bit (absent means always non-poison; enforced on dereference/deallocation). |

Each resolved flat buffer index is a `SymIdx`, driving four adaptive indexing tiers inside `SharedBuffer`:

1. **Static fast path (`idx.isStatic`, `!buf.useArray`)**: `O(1)` direct C++ lookup into `std::vector<Elem> elems`—zero Z3 arrays or ITE chains.
2. **Factored strided dynamic path (`idx.isStrided`, `stridedCount <= 8`, `!buf.useArray`)**: For single-dimension dynamic views like `ttg.memdesc_index` on a multi-stage buffer (when stride `S` is a power of two with `0 <= staticAcc < S`, or the dynamic index is a non-wrapping `<= 32`-bit value), flat indices can only hit `stridedBase + k * stridedStride` for `k ∈ [0, stridedCount)`. Reads and writes touch only those `O(numStages)` candidate slots.
3. **Small-buffer flat dynamic path (`numElems <= 8`, `!buf.useArray`)**: Non-strided dynamic accesses on tiny buffers stay on `elems` with a small pure-BV ITE chain over all `<= 8` entries, avoiding Z3 Array theory overhead.
4. **Lazy compact array promotion (`buf.useArray == true`)**: Triggered when `numElems > 8` on a non-strided dynamic access (or `stridedCount > 8`), or when merging against an already-promoted branch buffer. `promoteBufferToArray()` packs `elems` into compact Z3 arrays indexed by `bv(idxBits)` where `idxBits = max(1, ceil(log2(numElems)))`: `valArr`, `npArr`, and optional `rawBitsArr` / `anyZeroArr` (preserving `fastmath<nsz>` per element).

### 3.5 Hardware Descriptors (`TensorDescVal` & `BufferDescVal`) (`include/veriton/Memory.h`)

| Descriptor | Fields | Semantics Layer |
| :--- | :--- | :--- |
| `TensorDescVal` (`!tt.tensordesc`) | `base`, `shape[]` (`i32`), `strides[]` (`i64`), `blockShape`, `elemType`, `padNaN` (`Bool`) | Multi-dimensional bounds-checked view over global memory (`PAD_ZERO` or `PAD_NAN` on OOB loads; OOB stores dropped). |
| `BufferDescVal` (`!amdg.buffer_desc`) | `base`, `numRecords` (`i32`), `elemType` | AMDGPU raw buffer view over global memory with 32-bit modular byte offset arithmetic and 64-bit `<= numRecords` bounds check. |

---

## 4. How Memory Operations, Hazards, Control Flow, and Refinement Work

### 4.1 Global Loads, Stores, Atomics, and Forwarding (`lib/SMT/Memory.cpp`, `lib/SMT/Ops/TritonMemOps.cpp`)

Every global access runs through three stages:

1. **Mask, pointer, and permission UB**:
   - `evalMaskedPtrLane()` records UB if a mask lane is `poison` on a live path, or if a pointer lane is `poison` on an active lane (`active = pathCond && mask`, gated by `!hitUnrollBound`).
   - `loadBytes()` and `storeBytes()` compute `baseSlot = addr[ptrBits - 1 : granShift]` and `nSlots = nbytes / G`, checking `validRead[baseSlot + k]` (or `validWrite[baseSlot + k]`) for `k = 0 .. nSlots - 1`, recording UB if any accessed slot is unpermitted.
2. **Syntactic store-to-load forwarding & array access**:
   - Before touching `mem_`, `loadBytes()` decomposes each queried `slot` into `(baseAst, constOff)` modulo `2^slotBits` via `decomposeSlotAddr()` and scans `recentStores_` (up to 64 recent slot writes) backwards.
   - Provably disjoint stores (same `baseAst` with different `constOff`, or distinct constant slots) are skipped. If an unconditional exact slot match is reached with at most 16 intervening may-alias stores, `loadBytes()` emits a pure-BV ITE chain directly over those stores—leaving `hasReadInitMem_ = false`.
   - Otherwise `hasReadInitMem_` becomes `true` and the slot is selected from `mem_` (and `memNp_` unless `memNpAllTrue_`), concatenated in little-endian order, and decoded via `decodeLoadedBV()` (extracting the low `bw` bits for sub-byte or non-byte-multiple integers).
   - Non-volatile multi-lane `tt.load` and `tt.atomic_load` deduplicate identical `(ptr, mask, other)` lanes via `loadCache` (lane-CSE). Masked-off lanes return `other` (or `poison` if `other` is omitted).
   - `SymState::storeBytes()` flags an `UNKNOWN` approximation (`fastmath_nsz_sign_observable`) if storing a live `anyZero` float to global memory, then `MemoryState::storeBytes()` converts `elemToBV()` (zero-extending narrow integers to `8 * nbytes` bits), splits it into `nSlots` little-endian chunks, and updates `mem_`, `memNp_` (keeping `memNpAllTrue_` when storing non-poison into poison-free memory), `writtenAddrs_`, and `recentStores_`. Pointer-to-pointer loads/stores operate at full 64-bit width (`ptrBits = 64`, and `granularity = 1` on pointer loads).
3. **Atomics (`tt.atomic_load`, `tt.atomic_store`, `tt.atomic_rmw`, `tt.atomic_cas`)**:
   - Executed sequentially in single-CTA order. `tt.atomic_cas` checks poison on `ptr`, `cmp`, and the loaded `old` value, compares bit patterns via `elemToBV()`, and checks `validWrite` unconditionally on active lanes—matching Triton's spec that non-matching lanes write back `old`.

### 4.2 Volatile Reads (`loadVolatileBytes`)

In Triton IR, only `tt.load` and `ttg.async_copy_global_to_local` carry `isVolatile` (`tt.store` is non-volatile). When `isVolatile = true`:
1. A statically dead access (`active.isFalse()`) returns `poison` immediately without checking `validRead` or recording an event.
2. Otherwise `loadVolatileBytes()` checks `validRead` across all `nSlots` slots, reads from `vol_read_b<nbytes>[seq]` instead of `mem_` (preventing CSE or store-to-load forwarding across distinct volatile reads while keeping bitcasted widths distinct), advances `activeVolCount_` by `ite(active, 1, 0)`, and appends `VolatileEvent{active, addr, nbytes}` to `volatileEvents_`.

### 4.3 Descriptor Operations (`lib/SMT/Ops/TritonDescOps.cpp`)

- **`!tt.tensordesc` (`tt.descriptor_load`, `descriptor_store`, `descriptor_gather`, `descriptor_scatter`)**:
  - Poison indices or `shape` elements trigger UB on `pathCond`; poison `base` or `strides` trigger UB on active in-bounds lanes.
  - Per-dimension bounds checks `0 <= idx_d + c < shape_d` and stride products `(idx_d + c) * stride_d` are hoisted in 1D so an `M × N` block creates `O(M + N)` Z3 terms instead of `O(M × N)`.
  - Out-of-bounds lanes skip global memory entirely (no `validRead`/`validWrite` UB): loads return `0` (`PAD_ZERO`) or canonical NaN (`PAD_NAN`), and stores are dropped.
- **`!amdg.buffer_desc` (`amdg.buffer_load`, `buffer_store`)**:
  - Computes 32-bit modular byte offsets `vOff32 = (vOff * elemBytes) mod 2^32` and `sOff32 = (sOff * elemBytes) mod 2^32`, zero-extends both to 64-bit, sums them (`totalOff64`), and checks `totalOff64 + elemBytes <= numRecords` (defaulting `numRecords` to `2^31 - 2` when given a raw `!tt.ptr`).
  - Active lanes check poison on `base`, `numRecords`, and offsets; out-of-bounds lanes return `0` on loads (masked-off lanes return `other` or `0`) and drop stores.

### 4.4 SMEM / TMEM Views, Liveness, and Async Copy Hazards (`lib/SMT/SharedMemory.cpp`, `lib/SMT/Ops/GpuOps.cpp`)

- **SMEM vs. TMEM allocation & lifetime**: Both `ttg.local_alloc` and `ttng.tmem_alloc` allocate a disjoint `SharedBuffer` in `smem_` with `alive = true` (uninitialized lanes start as `poison`). `ttg.local_dealloc` checks `buf.alive` (double-free UB) and `!hasPendingWriteTo(bufId)` (deallocating a buffer with an in-flight async copy is UB), then updates `buf.alive = ite(active, false, buf.alive)`; accessing a dead buffer is use-after-free UB. TMEM ops (`ttng.tmem_load`, `tmem_store`, `tc_gen5_mma` accumulator `D`) do not check the SMEM `cp.async` hazard queue, whereas `tc_gen5_mma`'s SMEM inputs `A`/`B` do. `ttng.tmem_store` and `ttng.tc_gen5_mma` are predicated by `pred` (poison `pred` is UB; false `pred` skips buffer access; poison `useD` in `tc_gen5_mma` propagates `poison` into written elements rather than immediate UB). `ttg.barrier` and `ttng.tmem_wait` are modeled as no-ops.
- **View resolution (`resolveViewIndices`)**: For each lane in `md.shape`, coordinates are unpermuted through `perm`, shifted by `subviewOffsets`, and prefixed with `prefixIndices`. `ttg.memdesc_index` records index poison lazily in `md.np` (enforced on dereference/deallocation), and `ttg.memdesc_reshape` keeps leading `prefixIndices` dimensions while replacing the trailing dimensions of `baseShape` with the reshaped shape. Out-of-bounds view lanes map to `-1` (static) or `baseNumel` (dynamic): reads yield `poison` and writes are no-ops (not immediate UB).
- **Async copy queue & exact hazard detection**:
  - `ttg.async_copy_global_to_local` reads each lane from global memory (checking `validRead`; masked-off lanes fill `other` or **`0`**, matching `cp.async` zero-fill), checks `alive` and WAW hazards on the target view, and appends a `PendingAsyncCopy` to `curAsyncGroup_`.
  - `ttg.async_commit_group` moves `curAsyncGroup_` to the back of `pendingAsyncGroups_`.
  - `ttg.async_wait {num = N}` drains groups from the **front** while `pendingAsyncGroups_.size() > N`, applying their buffered writes to `smem_`.
  - Every `local_load`, `local_store`, `tc_gen5_mma` SMEM read, `async_copy_global_to_local`, and `local_dealloc` queries `hasPendingWriteTo()` across `curAsyncGroup_` and `pendingAsyncGroups_`. Any overlapping in-flight copy triggers immediate UB, computed **exactly**:
    - Both views static → sorted in-bounds flat-index intersection (`sortedInt64Overlap`).
    - Same `baseShape` → exact per-dimension interval intersection (`memDescViewsMayOverlap`, handling 64-bit modular wraparound via `symIntervalInBounds`).
    - Reshaped views (`baseShape` differs after `memdesc_reshape`) → `reshapedViewsOverlapExpr`: maximal static-interval compression when one side is static, direct pairwise equality when `M * N <= 256`, or an `O(M + N)` compact `Array(bv(idxBits), Bool)` bitset for large dynamic reshaped views.

### 4.5 Hopper & Blackwell Intra-CTA Async: MBarriers, TMA, WGMMA, and Async TCGen5 (`lib/SMT/NvidiaAsyncMemory.cpp`, `lib/SMT/Ops/NvidiaAsyncOps.cpp`)

- **Logical mbarriers (`ttng.init_barrier`, `inval_barrier`, `barrier_expect`, `arrive_barrier`, `wait_barrier`, `async_copy_mbarrier_arrive`)**:
  - Keyed by `(bufId, slot)` across static single barriers and dynamic `memdesc_index` arrays up to 16 slots. Accessing a live (non-invalidated) mbarrier slot with generic SMEM reads, writes, async copies, or `local_dealloc` is UB.
  - Double initialization, zero arrival count, operating on an uninitialized/invalidated barrier, invalidating a barrier with pending ops, arrival-count underflow, tx-count overflow, and tx-count over-delivery (`issuedTx > expectedTx` when `arriveCount == 0`) all trigger immediate UB.
  - `ttng.barrier_expect` both adds `expectedTx += size` and decrements `arriveCount` (by `num-warps` if `per_warp`, else `1`); `ttng.arrive_barrier` decrements `arriveCount` by `count` (checking `count % num-warps == 0` when `per_warp`); `ttng.async_copy_mbarrier_arrive` attaches all prior `cp.async` ops (committed and uncommitted) without detaching them from `cp.async` wait groups, decrementing `arriveCount` by `num-warps * threads-per-warp` when `noIncrement` is set.
  - A phase completes when `arriveCount == 0 && issuedTx == expectedTx`, flipping `phase ^= 1`, incrementing `completedPhases`, and resetting counters. `ttng.wait_barrier` requires `reqPhase ∈ {0, 1}`, triggers UB if `completedPhases == 0` (matching PTX ISA & VeriPTX) or `reqPhase == phase` (single-CTA deadlock), and otherwise commits only ops with `issuePhase < completedPhases` in strictly ascending `opId` order.
- **Async TMA loads & stores (`ttng.async_tma_copy_global_to_local`, `async_tma_copy_local_to_global`, `async_tma_store_wait`, `fence_async_shared`)**:
  - TMA loads read bounds-checked global lanes via shared descriptor helpers, record pending global read ranges (catching global WAR races against overlapping stores issued before `wait_barrier`), stage SMEM writes onto the target mbarrier, and add `numel * sizeof(T)` to `issuedTx` (supporting both `barrier_expect`-before-TMA and TMA-before-`barrier_expect` orderings).
  - TMA stores read SMEM, eagerly check global `validWrite`, global WAW hazards (against other pending TMA stores), and global WAR hazards (against pending TMA loads), and enqueue onto the back-aligned `pendingTmaStoreGroups_` FIFO. `ttng.async_tma_store_wait {pendings = N, read_only}` releases SMEM read hazards (`readPending = false`) while keeping `writePending = true` (catching overlapping global loads/stores until a non-`read_only` wait or top-level kernel exit `drainAllTmaStores()`).
- **Async WGMMA (`ttng.warp_group_dot`, `warp_group_dot_wait`, `ttg.barrier`)**:
  - Applies optional `useC` at `k = 0` so absent `useC`, `useC = true`, and `tt.dot` share the exact same left-associated IEEE-754 reduction tree.
  - Async WGMMA records SMEM input WAR hazards and tags the returned `TensorVal` with its `wgmmaId`. Reading an unwaited WGMMA register tensor is UB—except when passed to `warp_group_dot_wait`, chained as accumulator operand `C` of another (sync or async) `warp_group_dot`, passed through a same-type no-op layout cast / `tt.annotate`, or forwarded through control flow. Synchronous `warp_group_dot` drains prior pending WGMMA groups (`wgmma.wait_group 0`).
  - When `warpGroupLocal` is set on `num-warps > 4`, `warp_group_dot_wait` clears `resultPending` while keeping `smemReadPending` active until a subsequent `ttg.barrier` synchronizing `local` memory releases completed WGMMA SMEM reads.
- **Blackwell async TCGen5 (`ttng.tc_gen5_mma {is_async}`, `tc_gen5_commit`, `tc_gen5_fence`)**:
  - Pipelined async `tc_gen5_mma` ops targeting the same TMEM accumulator read the latest in-flight shadow values in strictly ascending `opId` order (`readBufferForPipelinedTcGen5`, filtering OOB sentinels and accelerating strided double-buffered views in $O(Q + W)$), while still checking TMEM WAR hazards, operand/accumulator self-aliasing, and SMEM input hazards.
  - Inline `barriers`/`barrier_preds` and `ttng.tc_gen5_commit` record sequential FIFO `TcGen5CommitRecord` cutoffs (even for empty commit groups), so waiting on any later commit completes all earlier TCGen5 ops in issue order without double-applying or overwriting TMEM with stale values.

### 4.6 Control-Flow Snapshots and Merges (`MemoryState::mergeFromIf`, `lib/SMT/CFGExecutor.cpp`)

At `scf.if` and multi-block CFG join points, only the snapshotted fields of `MemoryState` (§3.3) are rolled back and merged; accumulative fields (`nextBufId_`, `nextAsyncOpId_`, `nextWgmmaId_`, `writtenAddrs_`, `volatileEvents_`, `hasReadInitMem_`) persist across sibling branches:

- **Global memory**: `mem_ = ite(cond, tSnap.mem, fSnap.mem)` (and `memNp_`, preserving `memNpAllTrue_` when both branches stay poison-free). If neither branch modified global memory (`tSnap.mem == fSnap.mem && tSnap.memNp == fSnap.memNp`), `recentStores_` and `memHistoryComplete_` are preserved across pure control flow.
- **Shared buffers**: Buffers live in both snapshots merge elementwise when neither promoted to `Array`, or promote both to `Array` for an `O(1)` array ITE merge (`mergeSharedBuffer`). A buffer allocated in only one branch keeps `alive = cond && tb.alive` (or `!cond && fb.alive`).
- **Async queues & mbarriers**: Mbarrier states merge field-wise via `ite`. Pending `cp.async`, barrier write/read, TCGen5, TMA store, and WGMMA queues deduplicate matching pre-branch entries by monotonic `opId` / `wgmmaId` (collapsing `(cond && p) || (!cond && p)` to `p` so unrolled loops avoid exponential duplication), while FIFO wait queues align from the **back** so post-join `wait(N)` retains the `N` newest groups.
- **CFG multi-edge joins & `!ttg.memdesc` values**: `execCFG()` folds incoming edges sequentially via `mergeFromIf()`, and `iteSymVal()` merges `!ttg.memdesc` SSA values across branches when they refer to the same `bufId`, `shape`, `baseShape`, `perm`, and compatible prefix/subview ranks (merging index expressions with `ite`).

### 4.7 Memory & Volatile Refinement (`lib/SMT/Verifier.cpp`, `lib/SMT/Memory.cpp`, `lib/Eval/EvalCompare.cpp`)

`verifyFunctions()` checks refinement under `preconds && !src.hitUnrollBound && !tgt.hitUnrollBound && !src.ub` across four checks (with a syntactic fast-path when all queries simplify to `false` and a vacuous-unroll check returning `UNKNOWN` if every defined execution hits `--unroll`):

1. **Local buffers (`smem_`)**: Die at kernel exit; their effects are observable only via UB/hazards (Check 1), return values (Check 2), or global memory stores (Check 3).
2. **Check 1 + Check 3 — Global memory permissions & contents (`buildGlobalRefinementMismatch`)**:
   - Check 1 (`valid_read` / `valid_write`) already rejects any speculative read or write to a slot `src` did not read/write (including a no-op store writing back `init_mem[slot]`).
   - Check 3 (skipped if `--no-check-memory`, `src.mem.identicalGlobalTo(tgt.mem)`, or neither side wrote any address) introduces a fresh `slotBits` probe `mem_probe_addr` (shifted left by `granShift` when printing byte-address counterexamples), restricts it to the union of `writtenAddrs_` across `src` and `tgt`, and checks whether `srcNp && (!tgtNp || srcSlot != tgtSlot)` is satisfiable (where each slot holds `8 * G` bits; a `src` poison slot refines to anything).
   - **Pure-BV fast path**: When neither side read `init_mem` directly (`!hasReadInitMem_`) and both hold complete write histories totaling `<= 32` slot stores, `buildGlobalRefinementMismatch()` replays both store histories over a single scalar `mem_probe_init_val` (and `mem_probe_init_np`), keeping Check 3 in pure `QF_BV` with zero Z3 Array theory.
   - **Uninterpreted FP fast path**: Before full `QF_FPBV` bit-blasting, `FPAbstractor` (`lib/SMT/Solver.cpp`) abstracts heavy IEEE FP ops to uninterpreted functions; UNSAT proves Check 3 immediately.
3. **Check 4 — Volatile trace refinement (`buildVolatileMismatch`)**:
   - When both sides have unconditional or syntactically aligned active masks, compares `(active, addr, nbytes)` pairwise.
   - In general (e.g., branch-divergent or masked volatile loads whose events accumulated across branches), compacts active events in `O(N)` pure BV against a fresh symbolic `vol_probe_idx`: checks `sCnt == tCnt` and matching `(addr, nbytes)` for every `vol_probe_idx < sCnt`. Eliminating a provably dead/masked-off volatile load is therefore soundly allowed.
4. **Concrete precheck & `veriton-eval` parity**: `veriton-eval` mirrors global memory with a sparse byte map (`std::map<uint64_t, pair<bool, uint8_t>>`) seeded deterministically by `initByte(addr)`, disjoint `CSharedBuf` SMEM/TMEM buffers, async queues, and volatile logs. `compareConcreteRuns()` checks the same return, global-byte, and volatile refinement rules and checks `tgt.readAddrs ⊆ src.readAddrs` and `tgt.writeAddrs ⊆ src.writeAddrs` **independently** (mirroring `valid_read` vs. `valid_write`).

### 4.8 Model Scope & Limitations

- **Concurrency & ordering**: Single-CTA execution with intra-CTA async modeling (`cp.async`, mbarriers, TMA, WGMMA, async TCGen5); atomic `sem`/`scope` memory orderings, concurrent inter-CTA / multi-warp data races, `ttg.warp_specialize`, and cluster-scoped multi-CTA barriers (`ttg.num-ctas > 1`, `multicast`, `fromCTA`, `relaxed` mbarrier semantics) are not modeled (conservatively reported as `UNKNOWN` or unsupported).
- **No global pointer provenance**: Global pointers carry no object IDs or allocation bounds, so distinct pointer arguments may alias arbitrarily unless constrained by IR parameter attributes.
- **Bounded unrolling**: Loops and recursion are bounded by `--unroll` (gated by `!hitUnrollBound`), so counterexamples requiring deeper iterations are not explored.
- **Unsupported memory ops**: `ttng.async_tma_gather`/`scatter`/`reduce`, TMA `im2col`/`reportValidity`/`isVolatile`/packed FP4-FP6 encodings, `tt.descriptor_reduce`, `ttg.memdesc_reinterpret`, `ttg.global_scratch_alloc`, `!ttg.memdesc`/`!amdg.buffer_desc` function parameters, and `ttg.memdesc_index`/`ttg.memdesc_reshape` on already-transposed or subsliced views return `UNKNOWN` or an explicit unsupported error.

---

## 5. Where to Read Next in the Codebase

| Topic | File & Entry Points |
| :--- | :--- |
| Static slot granularity, compact pointer width & FP raw-bits analysis | `lib/SMT/MemoryAnalysis.cpp` (`analyzeGlobalMem`) |
| Core types (`Elem`, `SymIdx`, `MemDescVal`, `SharedBuffer`, `MemoryState`) | `include/veriton/Memory.h` |
| Live-path gating & global `anyZero` store guard | `include/veriton/Semantics.h` (`SymState::guardActive`, `storeBytes`) |
| Compact pointer args & `tt.divisibility` / `tt.contiguity` / `tt.constancy` hints | `lib/SMT/VerifierDetail.h` (`makeSymbolicArg`), `lib/SMT/SemanticsDetail.h` (`collectArgHintConstraints`) |
| Global load/store, forwarding, volatile reads, Check 3/4 queries & merges | `lib/SMT/Memory.cpp` (`loadBytes`, `storeBytes`, `loadVolatileBytes`, `buildGlobalRefinementMismatch`, `buildVolatileMismatch`, `mergeFromIf`) |
| SMEM/TMEM buffers, 4-tier indexing, async copy queue & exact hazard overlap | `lib/SMT/SharedMemory.cpp` (`resolveViewIndices`, `readBuffer`, `writeBuffer`, `hasPendingWriteTo`, `mergeSharedBuffer`) |
| Branch/CFG memory & `MemDescVal` merging | `lib/SMT/ControlFlow.cpp` (`iteSymVal`), `lib/SMT/CFGExecutor.cpp` (`execCFG`) |
| Global memory, pointer arithmetic & atomic op semantics | `lib/SMT/Ops/TritonMemOps.cpp`, `lib/SMT/Ops/TritonElemOps.cpp` (`AddPtrOp`, `IntToPtrOp`, `PtrToIntOp`) |
| TMA `!tt.tensordesc` & AMDGPU `!amdg.buffer_desc` semantics | `lib/SMT/Ops/TritonDescOps.cpp` |
| SMEM/TMEM/async op semantics (`ttg.*`, `ttng.*`) | `lib/SMT/Ops/GpuOps.cpp`, `lib/SMT/NvidiaAsyncMemory.cpp`, `lib/SMT/Ops/NvidiaAsyncOps.cpp` |
| Top-level refinement checks & `FPAbstractor` fast path | `lib/SMT/Verifier.cpp` (`verifyFunctions`), `lib/SMT/Solver.cpp` |
| Zero-Z3 concrete memory & async mirror (`veriton-eval`) | `lib/Eval/EvalState.cpp`, `lib/Eval/NvidiaAsyncState.cpp`, `lib/Eval/Ops/NvidiaAsyncOps.cpp`, `lib/Eval/EvalCompare.cpp` |
