// Upstream Triton regression: test/TritonNvidiaGPU/fuse_tmem_load_reduce.mlir
// Fusing tmem_load + tt.reduce(arith.maximumf) into tmem_load {redOp = max} without
// NaN = true drops NaN propagation.
// TEST-ARGS: --concrete-precheck
// ERROR: Value mismatch
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 2, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:103", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @src(%x: tensor<128x2xf32, #blocked>) -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>> {
    %t = ttng.tmem_alloc %x : (tensor<128x2xf32, #blocked>) -> !ttg.memdesc<128x2xf32, #tmem, #ttng.tensor_memory>
    %ld = ttng.tmem_load %t : !ttg.memdesc<128x2xf32, #tmem, #ttng.tensor_memory> -> tensor<128x2xf32, #blocked>
    %red = "tt.reduce"(%ld) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maximumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<128x2xf32, #blocked>) -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.return %red : tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
  }

  tt.func public @tgt(%x: tensor<128x2xf32, #blocked>) -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>> {
    %t = ttng.tmem_alloc %x : (tensor<128x2xf32, #blocked>) -> !ttg.memdesc<128x2xf32, #tmem, #ttng.tensor_memory>
    %ld, %red = ttng.tmem_load %t {redOp = #ttng.redOp<max>} : !ttg.memdesc<128x2xf32, #tmem, #ttng.tensor_memory> -> tensor<128x2xf32, #blocked>, tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.return %red : tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
  }
}
