// Ported from Alive2: alive-tv/memory/alloca-disjoint-fail.src.ll
// ERROR: Value mismatch
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%v1: i32, %v2: i32) -> i32 {
    %x = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %y = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %s1 = tt.splat %v1 : i32 -> tensor<1xi32, #blocked>
    %s2 = tt.splat %v2 : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %s1, %x : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    ttg.local_store %s2, %y : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %rx = ttg.local_load %x : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %out = tt.unsplat %rx : tensor<1xi32, #blocked>
    tt.return %out : i32
  }
  tt.func public @tgt(%v1: i32, %v2: i32) -> i32 {
    tt.return %v2 : i32
  }
}
