// Upstream Triton regression: python/test/regression/test_functional_regressions.py (issue #1601)
// In chained matmul dot(where(mask, dot(a, b^T), 0), c), dropping the intermediate
// mask leaks out-of-bounds dot products into the second matmul.
// TEST-ARGS: --concrete-precheck
// ERROR: Value mismatch
module {
  tt.func public @src(%a: tensor<2x2xf16>, %b: tensor<2x2xf16>, %c: tensor<2x2xf16>, %mask: tensor<2x2xi1>) -> tensor<2x2xf32> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %bt = tt.trans %b {order = array<i32: 1, 0>} : tensor<2x2xf16> -> tensor<2x2xf16>
    %inter = tt.dot %a, %bt, %z, inputPrecision = ieee : tensor<2x2xf16> * tensor<2x2xf16> -> tensor<2x2xf32>
    %masked = arith.select %mask, %inter, %z : tensor<2x2xi1>, tensor<2x2xf32>
    %m16 = arith.truncf %masked : tensor<2x2xf32> to tensor<2x2xf16>
    %out = tt.dot %m16, %c, %z, inputPrecision = ieee : tensor<2x2xf16> * tensor<2x2xf16> -> tensor<2x2xf32>
    tt.return %out : tensor<2x2xf32>
  }

  tt.func public @tgt(%a: tensor<2x2xf16>, %b: tensor<2x2xf16>, %c: tensor<2x2xf16>, %mask: tensor<2x2xi1>) -> tensor<2x2xf32> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %bt = tt.trans %b {order = array<i32: 1, 0>} : tensor<2x2xf16> -> tensor<2x2xf16>
    %inter = tt.dot %a, %bt, %z, inputPrecision = ieee : tensor<2x2xf16> * tensor<2x2xf16> -> tensor<2x2xf32>
    %m16 = arith.truncf %inter : tensor<2x2xf32> to tensor<2x2xf16>
    %out = tt.dot %m16, %c, %z, inputPrecision = ieee : tensor<2x2xf16> * tensor<2x2xf16> -> tensor<2x2xf32>
    tt.return %out : tensor<2x2xf32>
  }
}
