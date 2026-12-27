// Ported from Alive2: alive-tv/memory/glb-alloca-noalias.src.ll
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%glb: !tt.ptr<i8>) -> i8 {
    %ptr = ttg.local_alloc : () -> !ttg.memdesc<1xi8, #shared, #smem, mutable>
    %c10 = arith.constant dense<10> : tensor<1xi8, #blocked>
    ttg.local_store %c10, %ptr : tensor<1xi8, #blocked> -> !ttg.memdesc<1xi8, #shared, #smem, mutable>
    %c20 = arith.constant 20 : i8
    tt.store %glb, %c20 : !tt.ptr<i8>
    %vt = ttg.local_load %ptr : !ttg.memdesc<1xi8, #shared, #smem, mutable> -> tensor<1xi8, #blocked>
    %v = tt.unsplat %vt : tensor<1xi8, #blocked>
    tt.return %v : i8
  }
  tt.func public @tgt(%glb: !tt.ptr<i8>) -> i8 {
    %ptr = ttg.local_alloc : () -> !ttg.memdesc<1xi8, #shared, #smem, mutable>
    %c10 = arith.constant dense<10> : tensor<1xi8, #blocked>
    ttg.local_store %c10, %ptr : tensor<1xi8, #blocked> -> !ttg.memdesc<1xi8, #shared, #smem, mutable>
    %c20 = arith.constant 20 : i8
    tt.store %glb, %c20 : !tt.ptr<i8>
    %vt = ttg.local_load %ptr : !ttg.memdesc<1xi8, #shared, #smem, mutable> -> tensor<1xi8, #blocked>
    %r = arith.constant 10 : i8
    tt.return %r : i8
  }
}
