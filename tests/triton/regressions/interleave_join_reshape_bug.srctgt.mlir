// Upstream Triton regression: python/test/unit/language/test_core.py (test_interleave)
// Replacing interleave (join+reshape) with flat concatenation (join+trans+reshape) misorders lanes.
// ERROR: Value mismatch
module {
  tt.func public @src(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<8xi32> {
    %j = tt.join %a, %b : tensor<4xi32> -> tensor<4x2xi32>
    %r = tt.reshape %j : tensor<4x2xi32> -> tensor<8xi32>
    tt.return %r : tensor<8xi32>
  }

  tt.func public @tgt(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<8xi32> {
    %j = tt.join %a, %b : tensor<4xi32> -> tensor<4x2xi32>
    %jt = tt.trans %j {order = array<i32: 1, 0>} : tensor<4x2xi32> -> tensor<2x4xi32>
    %r = tt.reshape %jt : tensor<2x4xi32> -> tensor<8xi32>
    tt.return %r : tensor<8xi32>
  }
}
