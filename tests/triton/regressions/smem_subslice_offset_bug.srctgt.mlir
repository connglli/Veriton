// Upstream Triton regression: test/TritonGPU/memdesc-subview-split.mlir
// Wrong offset in ttg.memdesc_subslice reads the wrong half of shared memory.
// ERROR: Value mismatch
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @src(%x: tensor<8xi32, #blocked>) -> tensor<4xi32, #blocked> {
    %buf = ttg.local_alloc %x : (tensor<8xi32, #blocked>) -> !ttg.memdesc<8xi32, #shared, #smem>
    %sub = ttg.memdesc_subslice %buf[4] : !ttg.memdesc<8xi32, #shared, #smem> -> !ttg.memdesc<4xi32, #shared, #smem, 8>
    %r = ttg.local_load %sub : !ttg.memdesc<4xi32, #shared, #smem, 8> -> tensor<4xi32, #blocked>
    ttg.local_dealloc %buf : !ttg.memdesc<8xi32, #shared, #smem>
    tt.return %r : tensor<4xi32, #blocked>
  }

  tt.func public @tgt(%x: tensor<8xi32, #blocked>) -> tensor<4xi32, #blocked> {
    %buf = ttg.local_alloc %x : (tensor<8xi32, #blocked>) -> !ttg.memdesc<8xi32, #shared, #smem>
    %sub = ttg.memdesc_subslice %buf[0] : !ttg.memdesc<8xi32, #shared, #smem> -> !ttg.memdesc<4xi32, #shared, #smem, 8>
    %r = ttg.local_load %sub : !ttg.memdesc<4xi32, #shared, #smem, 8> -> tensor<4xi32, #blocked>
    ttg.local_dealloc %buf : !ttg.memdesc<8xi32, #shared, #smem>
    tt.return %r : tensor<4xi32, #blocked>
  }
}
