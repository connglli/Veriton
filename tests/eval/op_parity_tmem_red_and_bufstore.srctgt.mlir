// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-eval --arg=0=#x10000 %s | grep -q "DISAGREE_EQUAL"
#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 16, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @src(%base: !tt.ptr<f32>) -> tensor<128xf32, #slice> {
    %c = arith.constant dense<2.0> : tensor<128x16xf32, #blocked>
    %tm = ttng.tmem_alloc %c : (tensor<128x16xf32, #blocked>) -> !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    %ld, %red = ttng.tmem_load %tm {redOp = #ttng.redOp<max>} : !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x16xf32, #blocked>, tensor<128xf32, #slice>
    %offs = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #slice>
    amdg.buffer_store %red, %base[%offs] : !tt.ptr<f32> -> tensor<128xf32, #slice>
    tt.return %red : tensor<128xf32, #slice>
  }
  tt.func public @tgt(%base: !tt.ptr<f32>) -> tensor<128xf32, #slice> {
    %c = arith.constant dense<2.0> : tensor<128x16xf32, #blocked>
    %tm = ttng.tmem_alloc %c : (tensor<128x16xf32, #blocked>) -> !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    %ld, %red = ttng.tmem_load %tm {redOp = #ttng.redOp<max>} : !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x16xf32, #blocked>, tensor<128xf32, #slice>
    %offs = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #slice>
    amdg.buffer_store %red, %base[%offs] : !tt.ptr<f32> -> tensor<128xf32, #slice>
    tt.return %red : tensor<128xf32, #slice>
  }
}
