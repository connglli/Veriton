// Verify ttng.tmem_load MIN reduction breaks +0.0 vs -0.0 ties to -0.0 in both
// SMT and Eval (matching IEEE minimumf).
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-eval %s | grep -q "DISAGREE_EQUAL"
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice0 = #ttg.slice<{dim = 0, parent = #blocked}>
#slice1 = #ttg.slice<{dim = 1, parent = #blocked}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 2, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @src() -> tensor<128xf32, #slice1> {
    %pos = arith.constant dense<0.0> : tensor<128x2xf32, #blocked>
    %neg = arith.constant dense<-0.0> : tensor<128x2xf32, #blocked>
    %r = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32, #slice0>
    %re = tt.expand_dims %r {axis = 0 : i32} : tensor<2xi32, #slice0> -> tensor<1x2xi32, #blocked>
    %rb = tt.broadcast %re : tensor<1x2xi32, #blocked> -> tensor<128x2xi32, #blocked>
    %z = arith.constant dense<0> : tensor<128x2xi32, #blocked>
    %sel = arith.cmpi eq, %rb, %z : tensor<128x2xi32, #blocked>
    %m2 = arith.select %sel, %pos, %neg : tensor<128x2xi1, #blocked>, tensor<128x2xf32, #blocked>
    %tm = ttng.tmem_alloc %m2 : (tensor<128x2xf32, #blocked>) -> !ttg.memdesc<128x2xf32, #tmem, #ttng.tensor_memory, mutable>
    %ld, %red = ttng.tmem_load %tm {redOp = #ttng.redOp<min>} : !ttg.memdesc<128x2xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x2xf32, #blocked>, tensor<128xf32, #slice1>
    tt.return %red : tensor<128xf32, #slice1>
  }

  tt.func public @tgt() -> tensor<128xf32, #slice1> {
    %n = arith.constant dense<-0.0> : tensor<128xf32, #slice1>
    tt.return %n : tensor<128xf32, #slice1>
  }
}
