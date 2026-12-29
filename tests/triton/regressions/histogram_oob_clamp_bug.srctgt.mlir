// Upstream Triton regression: python/test/unit/language/test_core.py (test_histogram_out_of_range)
// tt.histogram ignores out-of-range and negative inputs; clamping values into [0, N-1]
// corrupts the boundary bins.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<8xi32>) -> tensor<4xi32> {
    %h = tt.histogram %x : tensor<8xi32> -> tensor<4xi32>
    tt.return %h : tensor<4xi32>
  }

  tt.func public @tgt(%x: tensor<8xi32>) -> tensor<4xi32> {
    %c0 = arith.constant dense<0> : tensor<8xi32>
    %c3 = arith.constant dense<3> : tensor<8xi32>
    %lo = arith.maxsi %x, %c0 : tensor<8xi32>
    %clamped = arith.minsi %lo, %c3 : tensor<8xi32>
    %h = tt.histogram %clamped : tensor<8xi32> -> tensor<4xi32>
    tt.return %h : tensor<4xi32>
  }
}
