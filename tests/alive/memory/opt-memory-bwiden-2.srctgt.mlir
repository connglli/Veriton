// Ported from Alive2: alive-tv/opt-memory/bwiden_2.src.ll
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src() -> i32 {
    %a = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %c = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %v1 = arith.constant dense<1> : tensor<1xi32, #blocked>
    %v257 = arith.constant dense<257> : tensor<1xi16, #blocked>
    %v3 = arith.constant dense<3> : tensor<1xi32, #blocked>
    ttg.local_store %v1, %a : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    ttg.local_store %v257, %b : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    ttg.local_store %v3, %c : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %xt = ttg.local_load %a : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %y0t = ttg.local_load %b : !ttg.memdesc<1xi16, #shared, #smem, mutable> -> tensor<1xi16, #blocked>
    %zt = ttg.local_load %c : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %x = tt.unsplat %xt : tensor<1xi32, #blocked>
    %y0 = tt.unsplat %y0t : tensor<1xi16, #blocked>
    %y = arith.extui %y0 : i16 to i32
    %z = tt.unsplat %zt : tensor<1xi32, #blocked>
    %r1 = arith.addi %x, %y : i32
    %r2 = arith.addi %r1, %z : i32
    tt.return %r2 : i32
  }
  tt.func public @tgt() -> i32 {
    %r = arith.constant 261 : i32
    tt.return %r : i32
  }
}
