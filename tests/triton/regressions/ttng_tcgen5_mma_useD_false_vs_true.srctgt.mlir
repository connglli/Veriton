// Upstream Triton regression: test/TritonNvidiaGPU/canonicalize.mlir (tc_gen5_mma useD)
// Flipping useD from false to true accumulates stale TMEM contents instead of zero-initializing.
// ERROR: Value mismatch
#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared_a = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 16, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @src(%init: f32) -> tensor<128x16xf32, #blocked> {
    %true = arith.constant true
    %false = arith.constant false
    %ca = arith.constant dense<1.0> : tensor<128x16xf16, #blocked>
    %cb = arith.constant dense<1.0> : tensor<16x16xf16, #blocked>
    %c0 = tt.splat %init : f32 -> tensor<128x16xf32, #blocked>
    %sa = ttg.local_alloc %ca : (tensor<128x16xf16, #blocked>) -> !ttg.memdesc<128x16xf16, #shared_a, #smem>
    %sb = ttg.local_alloc %cb : (tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared_b, #smem>
    %d = ttng.tmem_alloc %c0 : (tensor<128x16xf32, #blocked>) -> !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tc_gen5_mma %sa, %sb, %d, %false, %true : !ttg.memdesc<128x16xf16, #shared_a, #smem>, !ttg.memdesc<16x16xf16, #shared_b, #smem>, !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    %r = ttng.tmem_load %d : !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x16xf32, #blocked>
    tt.return %r : tensor<128x16xf32, #blocked>
  }

  tt.func public @tgt(%init: f32) -> tensor<128x16xf32, #blocked> {
    %true = arith.constant true
    %ca = arith.constant dense<1.0> : tensor<128x16xf16, #blocked>
    %cb = arith.constant dense<1.0> : tensor<16x16xf16, #blocked>
    %c0 = tt.splat %init : f32 -> tensor<128x16xf32, #blocked>
    %sa = ttg.local_alloc %ca : (tensor<128x16xf16, #blocked>) -> !ttg.memdesc<128x16xf16, #shared_a, #smem>
    %sb = ttg.local_alloc %cb : (tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared_b, #smem>
    %d = ttng.tmem_alloc %c0 : (tensor<128x16xf32, #blocked>) -> !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tc_gen5_mma %sa, %sb, %d, %true, %true : !ttg.memdesc<128x16xf16, #shared_a, #smem>, !ttg.memdesc<16x16xf16, #shared_b, #smem>, !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    %r = ttng.tmem_load %d : !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x16xf32, #blocked>
    tt.return %r : tensor<128x16xf32, #blocked>
  }
}
