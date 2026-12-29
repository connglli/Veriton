// Upstream Triton regression: python/test/unit/language/test_standard.py (test_squeeze / test_unsqueeze)
// Transposing before flattening changes ravel order relative to squeeze + reshape.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<2x1x4xi32>) -> tensor<8xi32> {
    %s = tt.reshape %x : tensor<2x1x4xi32> -> tensor<2x4xi32>
    %r = tt.reshape %s : tensor<2x4xi32> -> tensor<8xi32>
    tt.return %r : tensor<8xi32>
  }

  tt.func public @tgt(%x: tensor<2x1x4xi32>) -> tensor<8xi32> {
    %s = tt.reshape %x : tensor<2x1x4xi32> -> tensor<2x4xi32>
    %t = tt.trans %s {order = array<i32: 1, 0>} : tensor<2x4xi32> -> tensor<4x2xi32>
    %r = tt.reshape %t : tensor<4x2xi32> -> tensor<8xi32>
    tt.return %r : tensor<8xi32>
  }
}
