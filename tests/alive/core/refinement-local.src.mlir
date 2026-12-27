// Ported from Alive2: alive-tv/refinement/local.src.ll
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [4], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 4 : i32} {
  tt.func public @f() {
    %p = ttg.local_alloc : () -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %c0 = arith.constant dense<0> : tensor<4xi32, #blocked>
    ttg.local_store %c0, %p : tensor<4xi32, #blocked> -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    tt.return
  }
}
