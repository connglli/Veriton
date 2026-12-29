// Upstream Triton regression: test/TritonGPU/canonicalize.mlir (memdesc_trans)
// Dropping ttg.memdesc_trans on a 2D shared-memory descriptor returns untransposed lanes.
// ERROR: Value mismatch
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#shared_t = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @src(%x: tensor<2x2xi32, #blocked>) -> tensor<2x2xi32, #blocked> {
    %buf = ttg.local_alloc %x : (tensor<2x2xi32, #blocked>) -> !ttg.memdesc<2x2xi32, #shared, #smem>
    %tr = ttg.memdesc_trans %buf {order = array<i32: 1, 0>} : !ttg.memdesc<2x2xi32, #shared, #smem> -> !ttg.memdesc<2x2xi32, #shared_t, #smem>
    %r = ttg.local_load %tr : !ttg.memdesc<2x2xi32, #shared_t, #smem> -> tensor<2x2xi32, #blocked>
    ttg.local_dealloc %buf : !ttg.memdesc<2x2xi32, #shared, #smem>
    tt.return %r : tensor<2x2xi32, #blocked>
  }

  tt.func public @tgt(%x: tensor<2x2xi32, #blocked>) -> tensor<2x2xi32, #blocked> {
    %buf = ttg.local_alloc %x : (tensor<2x2xi32, #blocked>) -> !ttg.memdesc<2x2xi32, #shared, #smem>
    %r = ttg.local_load %buf : !ttg.memdesc<2x2xi32, #shared, #smem> -> tensor<2x2xi32, #blocked>
    ttg.local_dealloc %buf : !ttg.memdesc<2x2xi32, #shared, #smem>
    tt.return %r : tensor<2x2xi32, #blocked>
  }
}
