// Ported from Alive2: alive-tv/memory/alloca-removal.src.ll
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%x: i64) -> i64 {
    %items = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %z = arith.constant dense<0> : tensor<1xi32, #blocked>
    ttg.local_store %z, %items : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    ttg.local_dealloc %items : !ttg.memdesc<1xi32, #shared, #smem, mutable>
    tt.return %x : i64
  }
  tt.func public @tgt(%x: i64) -> i64 {
    tt.return %x : i64
  }
}
