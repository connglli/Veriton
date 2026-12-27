// Ported from Alive2: alive-tv/memory/uninit-ptr-mem.srctgt.ll
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src() -> i64 {
    %retval = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %vt = ttg.local_load %retval : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked>
    %v = tt.unsplat %vt : tensor<1xi64, #blocked>
    tt.return %v : i64
  }
  tt.func public @tgt() -> i64 {
    %p = ub.poison : i64
    tt.return %p : i64
  }
}
