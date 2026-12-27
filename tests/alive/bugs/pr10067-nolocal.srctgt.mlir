// Ported from Alive2: alive-tv/bugs/pr10067-nolocal.srctgt.ll
// ERROR: Value mismatch
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%init_val: tensor<2xi32, #blocked2>) -> i32 {
    %c0 = arith.constant 0 : i32
    %z1 = tt.splat %c0 : i32 -> tensor<1xi32, #blocked1>
    %x = ttg.local_alloc : () -> !ttg.memdesc<2xi32, #shared, #smem, mutable>
    %y = ttg.local_alloc : () -> !ttg.memdesc<2xi32, #shared, #smem, mutable>
    ttg.local_store %init_val, %x : tensor<2xi32, #blocked2> -> !ttg.memdesc<2xi32, #shared, #smem, mutable>
    %y0 = ttg.memdesc_subslice %y[0] : !ttg.memdesc<2xi32, #shared, #smem, mutable> -> !ttg.memdesc<1xi32, #shared, #smem, mutable, 2>
    %y1 = ttg.memdesc_subslice %y[1] : !ttg.memdesc<2xi32, #shared, #smem, mutable> -> !ttg.memdesc<1xi32, #shared, #smem, mutable, 2>
    ttg.local_store %z1, %y0 : tensor<1xi32, #blocked1> -> !ttg.memdesc<1xi32, #shared, #smem, mutable, 2>
    ttg.local_store %z1, %y1 : tensor<1xi32, #blocked1> -> !ttg.memdesc<1xi32, #shared, #smem, mutable, 2>
    %ld = ttg.local_load %x : !ttg.memdesc<2xi32, #shared, #smem, mutable> -> tensor<2xi32, #blocked2>
    ttg.local_store %ld, %y : tensor<2xi32, #blocked2> -> !ttg.memdesc<2xi32, #shared, #smem, mutable>
    %rt = ttg.local_load %y0 : !ttg.memdesc<1xi32, #shared, #smem, mutable, 2> -> tensor<1xi32, #blocked1>
    %ret = tt.unsplat %rt : tensor<1xi32, #blocked1>
    tt.return %ret : i32
  }
  tt.func public @tgt(%init_val: tensor<2xi32, #blocked2>) -> i32 {
    %c0 = arith.constant 0 : i32
    %z1 = tt.splat %c0 : i32 -> tensor<1xi32, #blocked1>
    %x = ttg.local_alloc : () -> !ttg.memdesc<2xi32, #shared, #smem, mutable>
    %y = ttg.local_alloc : () -> !ttg.memdesc<2xi32, #shared, #smem, mutable>
    ttg.local_store %init_val, %y : tensor<2xi32, #blocked2> -> !ttg.memdesc<2xi32, #shared, #smem, mutable>
    %y0 = ttg.memdesc_subslice %y[0] : !ttg.memdesc<2xi32, #shared, #smem, mutable> -> !ttg.memdesc<1xi32, #shared, #smem, mutable, 2>
    %y1 = ttg.memdesc_subslice %y[1] : !ttg.memdesc<2xi32, #shared, #smem, mutable> -> !ttg.memdesc<1xi32, #shared, #smem, mutable, 2>
    ttg.local_store %z1, %y0 : tensor<1xi32, #blocked1> -> !ttg.memdesc<1xi32, #shared, #smem, mutable, 2>
    ttg.local_store %z1, %y1 : tensor<1xi32, #blocked1> -> !ttg.memdesc<1xi32, #shared, #smem, mutable, 2>
    %rt = ttg.local_load %y0 : !ttg.memdesc<1xi32, #shared, #smem, mutable, 2> -> tensor<1xi32, #blocked1>
    %ret = tt.unsplat %rt : tensor<1xi32, #blocked1>
    tt.return %ret : i32
  }
}
