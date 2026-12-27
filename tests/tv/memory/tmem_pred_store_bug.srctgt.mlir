// Dropping the predicate on ttng.tmem_store overwrites TMEM when %pred == false.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 16, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @src(%init: i32, %nv: i32, %pred: i1) -> tensor<128x16xi32, #blocked> {
    %true = arith.constant true
    %s0 = tt.splat %init : i32 -> tensor<128x16xi32, #blocked>
    %s1 = tt.splat %nv : i32 -> tensor<128x16xi32, #blocked>
    %tm = ttng.tmem_alloc %s0 : (tensor<128x16xi32, #blocked>) -> !ttg.memdesc<128x16xi32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tmem_store %s1, %tm, %pred : tensor<128x16xi32, #blocked> -> !ttg.memdesc<128x16xi32, #tmem, #ttng.tensor_memory, mutable>
    %out = ttng.tmem_load %tm : !ttg.memdesc<128x16xi32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x16xi32, #blocked>
    tt.return %out : tensor<128x16xi32, #blocked>
  }
  tt.func public @tgt(%init: i32, %nv: i32, %pred: i1) -> tensor<128x16xi32, #blocked> {
    %true = arith.constant true
    %s0 = tt.splat %init : i32 -> tensor<128x16xi32, #blocked>
    %s1 = tt.splat %nv : i32 -> tensor<128x16xi32, #blocked>
    %tm = ttng.tmem_alloc %s0 : (tensor<128x16xi32, #blocked>) -> !ttg.memdesc<128x16xi32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tmem_store %s1, %tm, %true : tensor<128x16xi32, #blocked> -> !ttg.memdesc<128x16xi32, #tmem, #ttng.tensor_memory, mutable>
    %out = ttng.tmem_load %tm : !ttg.memdesc<128x16xi32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x16xi32, #blocked>
    tt.return %out : tensor<128x16xi32, #blocked>
  }
}
