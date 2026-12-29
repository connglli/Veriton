// Upstream Triton regression: shared-memory lifetime / allocation safety
// Placing ttg.local_dealloc before the final ttg.local_load causes use-after-free UB.
// ERROR: Source is more defined than target
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  tt.func public @src(%x: tensor<4xi32, #blocked>) -> tensor<4xi32, #blocked> {
    %buf = ttg.local_alloc %x : (tensor<4xi32, #blocked>) -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %v = ttg.local_load %buf : !ttg.memdesc<4xi32, #shared, #smem, mutable> -> tensor<4xi32, #blocked>
    ttg.local_dealloc %buf : !ttg.memdesc<4xi32, #shared, #smem, mutable>
    tt.return %v : tensor<4xi32, #blocked>
  }

  tt.func public @tgt(%x: tensor<4xi32, #blocked>) -> tensor<4xi32, #blocked> {
    %buf = ttg.local_alloc %x : (tensor<4xi32, #blocked>) -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    ttg.local_dealloc %buf : !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %v = ttg.local_load %buf : !ttg.memdesc<4xi32, #shared, #smem, mutable> -> tensor<4xi32, #blocked>
    tt.return %v : tensor<4xi32, #blocked>
  }
}
