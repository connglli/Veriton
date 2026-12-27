// Ported from Alive2: alive-tv/memory/free-ub-useafterfree-1.src.ll
// Loading from SMEM after local_dealloc is UB, so returning 42 is a valid refinement.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src() -> i8 {
    %ptr = ttg.local_alloc : () -> !ttg.memdesc<1xi8, #shared, #smem, mutable>
    %c10 = arith.constant dense<10> : tensor<1xi8, #blocked>
    ttg.local_store %c10, %ptr : tensor<1xi8, #blocked> -> !ttg.memdesc<1xi8, #shared, #smem, mutable>
    ttg.local_dealloc %ptr : !ttg.memdesc<1xi8, #shared, #smem, mutable>
    %vt = ttg.local_load %ptr : !ttg.memdesc<1xi8, #shared, #smem, mutable> -> tensor<1xi8, #blocked>
    %v = tt.unsplat %vt : tensor<1xi8, #blocked>
    tt.return %v : i8
  }
  tt.func public @tgt() -> i8 {
    %c42 = arith.constant 42 : i8
    tt.return %c42 : i8
  }
}
