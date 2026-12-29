// Upstream Triton regression: python/test/unit/language/test_random.py (issue #10597)
// uint_to_uniform_float folds negative i32 via (x ^ -1) to avoid INT32_MIN overflow;
// replacing it with math.absi miscompiles on INT32_MIN (produces -1.0 instead of ~1.0).
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<2xi32>) -> tensor<2xf32> {
    %zero = arith.constant dense<0> : tensor<2xi32>
    %neg1 = arith.constant dense<-1> : tensor<2xi32>
    %scale = arith.constant dense<4.6566126E-10> : tensor<2xf32>
    %lt = arith.cmpi slt, %x, %zero : tensor<2xi32>
    %inv = arith.xori %x, %neg1 : tensor<2xi32>
    %folded = arith.select %lt, %inv, %x : tensor<2xi1>, tensor<2xi32>
    %f = arith.sitofp %folded : tensor<2xi32> to tensor<2xf32>
    %out = arith.mulf %f, %scale : tensor<2xf32>
    tt.return %out : tensor<2xf32>
  }

  tt.func public @tgt(%x: tensor<2xi32>) -> tensor<2xf32> {
    %scale = arith.constant dense<4.6566126E-10> : tensor<2xf32>
    %folded = math.absi %x : tensor<2xi32>
    %f = arith.sitofp %folded : tensor<2xi32> to tensor<2xf32>
    %out = arith.mulf %f, %scale : tensor<2xf32>
    tt.return %out : tensor<2xf32>
  }
}
