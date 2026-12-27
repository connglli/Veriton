// Stripping tmem_alloc init when tc_gen5_mma pred can be false exposes uninit poison.
// ERROR: Target is more poisonous than source
// EXPECT-EVAL: CONFIRMED_VAL
#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 16, colStride = 1>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @src(%pred: i1) -> tensor<128x16xf32, #blocked> {
    %false = arith.constant false
    %c0 = arith.constant dense<0.0> : tensor<128x16xf32, #blocked>
    %ca = arith.constant dense<1.0> : tensor<128x16xf16, #blocked>
    %cb = arith.constant dense<1.0> : tensor<16x16xf16, #blocked>
    %a = ttg.local_alloc %ca : (tensor<128x16xf16, #blocked>) -> !ttg.memdesc<128x16xf16, #shared, #smem>
    %b = ttg.local_alloc %cb : (tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared, #smem>
    %d = ttng.tmem_alloc %c0 : (tensor<128x16xf32, #blocked>) -> !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tc_gen5_mma %a, %b, %d, %false, %pred : !ttg.memdesc<128x16xf16, #shared, #smem>, !ttg.memdesc<16x16xf16, #shared, #smem>, !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    %out = ttng.tmem_load %d : !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x16xf32, #blocked>
    tt.return %out : tensor<128x16xf32, #blocked>
  }
  tt.func public @tgt(%pred: i1) -> tensor<128x16xf32, #blocked> {
    %false = arith.constant false
    %ca = arith.constant dense<1.0> : tensor<128x16xf16, #blocked>
    %cb = arith.constant dense<1.0> : tensor<16x16xf16, #blocked>
    %a = ttg.local_alloc %ca : (tensor<128x16xf16, #blocked>) -> !ttg.memdesc<128x16xf16, #shared, #smem>
    %b = ttg.local_alloc %cb : (tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared, #smem>
    %d = ttng.tmem_alloc : () -> !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tc_gen5_mma %a, %b, %d, %false, %pred : !ttg.memdesc<128x16xf16, #shared, #smem>, !ttg.memdesc<16x16xf16, #shared, #smem>, !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    %out = ttng.tmem_load %d : !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x16xf32, #blocked>
    tt.return %out : tensor<128x16xf32, #blocked>
  }
}
