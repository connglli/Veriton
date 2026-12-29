// Upstream Triton regression: test/TritonNvidiaGPU/canonicalize.mlir (false_tmem_store)
// Executing tmem_store unconditionally when pred is false clobbers tensor memory.
// ERROR: Value mismatch
#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 16, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @src(%init: f32, %val: f32, %pred: i1) -> tensor<128x16xf32, #blocked> {
    %ci = tt.splat %init : f32 -> tensor<128x16xf32, #blocked>
    %cv = tt.splat %val : f32 -> tensor<128x16xf32, #blocked>
    %d = ttng.tmem_alloc %ci : (tensor<128x16xf32, #blocked>) -> !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tmem_store %cv, %d, %pred : tensor<128x16xf32, #blocked> -> !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    %r = ttng.tmem_load %d : !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x16xf32, #blocked>
    tt.return %r : tensor<128x16xf32, #blocked>
  }

  tt.func public @tgt(%init: f32, %val: f32, %pred: i1) -> tensor<128x16xf32, #blocked> {
    %true = arith.constant true
    %ci = tt.splat %init : f32 -> tensor<128x16xf32, #blocked>
    %cv = tt.splat %val : f32 -> tensor<128x16xf32, #blocked>
    %d = ttng.tmem_alloc %ci : (tensor<128x16xf32, #blocked>) -> !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tmem_store %cv, %d, %true : tensor<128x16xf32, #blocked> -> !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    %r = ttng.tmem_load %d : !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x16xf32, #blocked>
    tt.return %r : tensor<128x16xf32, #blocked>
  }
}
