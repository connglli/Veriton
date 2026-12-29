// Upstream Triton regression: python/test/unit/language/test_core.py (test_cat)
// Swapping operands of tl.cat (join+trans+reshape) reverses the concatenated halves.
// ERROR: Value mismatch
module {
  tt.func public @src(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<8xi32> {
    %j = tt.join %a, %b : tensor<4xi32> -> tensor<4x2xi32>
    %jt = tt.trans %j {order = array<i32: 1, 0>} : tensor<4x2xi32> -> tensor<2x4xi32>
    %r = tt.reshape %jt : tensor<2x4xi32> -> tensor<8xi32>
    tt.return %r : tensor<8xi32>
  }

  tt.func public @tgt(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<8xi32> {
    %j = tt.join %b, %a : tensor<4xi32> -> tensor<4x2xi32>
    %jt = tt.trans %j {order = array<i32: 1, 0>} : tensor<4x2xi32> -> tensor<2x4xi32>
    %r = tt.reshape %jt : tensor<2x4xi32> -> tensor<8xi32>
    tt.return %r : tensor<8xi32>
  }
}
