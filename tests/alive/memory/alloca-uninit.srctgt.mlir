// Ported from Alive2: alive-tv/memory/alloca-uninit.src.ll
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src() -> i16 {
    %p = ttg.local_alloc : () -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %vt = ttg.local_load %p : !ttg.memdesc<1xi16, #shared, #smem, mutable> -> tensor<1xi16, #blocked>
    %v = tt.unsplat %vt : tensor<1xi16, #blocked>
    %res0 = arith.addi %v, %v : i16
    %c1 = arith.constant 1 : i16
    %res = arith.addi %res0, %c1 : i16
    tt.return %res : i16
  }
  tt.func public @tgt() -> i16 {
    %p = ttg.local_alloc : () -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %vt = ttg.local_load %p : !ttg.memdesc<1xi16, #shared, #smem, mutable> -> tensor<1xi16, #blocked>
    %v = tt.unsplat %vt : tensor<1xi16, #blocked>
    tt.return %v : i16
  }
}
