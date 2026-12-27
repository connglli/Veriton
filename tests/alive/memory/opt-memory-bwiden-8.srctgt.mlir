// Ported from Alive2: alive-tv/opt-memory/bwiden_8.src.ll
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src() -> i64 {
    %a = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %c = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %v1 = arith.constant dense<1> : tensor<1xi64, #blocked>
    %v2 = arith.constant dense<2> : tensor<1xi64, #blocked>
    %v3 = arith.constant dense<3> : tensor<1xi64, #blocked>
    ttg.local_store %v1, %a : tensor<1xi64, #blocked> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.local_store %v2, %b : tensor<1xi64, #blocked> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.local_store %v3, %c : tensor<1xi64, #blocked> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %xt = ttg.local_load %a : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked>
    %yt = ttg.local_load %b : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked>
    %zt = ttg.local_load %c : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked>
    %x = tt.unsplat %xt : tensor<1xi64, #blocked>
    %y = tt.unsplat %yt : tensor<1xi64, #blocked>
    %z = tt.unsplat %zt : tensor<1xi64, #blocked>
    %r1 = arith.addi %x, %y : i64
    %r2 = arith.addi %r1, %z : i64
    tt.return %r2 : i64
  }
  tt.func public @tgt() -> i64 {
    %r = arith.constant 6 : i64
    tt.return %r : i64
  }
}
