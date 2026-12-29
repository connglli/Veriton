// Upstream Triton regression: python/test/unit/language/test_core.py (test_dot_multidim)
// Transposing the batch dimension [1, 0, 2] instead of [0, 2, 1] corrupts batched 3D dot.
// ERROR: Value mismatch
module {
  tt.func public @src(%a: tensor<2x2x2xi8>, %b: tensor<2x2x2xi8>) -> tensor<2x2x2xi32> {
    %z = arith.constant dense<0> : tensor<2x2x2xi32>
    %at = tt.trans %a {order = array<i32: 0, 2, 1>} : tensor<2x2x2xi8> -> tensor<2x2x2xi8>
    %c = tt.dot %at, %b, %z : tensor<2x2x2xi8> * tensor<2x2x2xi8> -> tensor<2x2x2xi32>
    tt.return %c : tensor<2x2x2xi32>
  }

  tt.func public @tgt(%a: tensor<2x2x2xi8>, %b: tensor<2x2x2xi8>) -> tensor<2x2x2xi32> {
    %z = arith.constant dense<0> : tensor<2x2x2xi32>
    %at = tt.trans %a {order = array<i32: 1, 0, 2>} : tensor<2x2x2xi8> -> tensor<2x2x2xi8>
    %c = tt.dot %at, %b, %z : tensor<2x2x2xi8> * tensor<2x2x2xi8> -> tensor<2x2x2xi32>
    tt.return %c : tensor<2x2x2xi32>
  }
}
