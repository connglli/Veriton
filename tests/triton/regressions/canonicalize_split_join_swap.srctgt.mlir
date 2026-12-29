// Upstream Triton regression: test/Triton/canonicalize.mlir (@split_join)
// Folding split(join(a, b)) must preserve operand order (a, b), not swap to (b, a).
// ERROR: Value mismatch
module {
  tt.func public @src(%a: tensor<4xi32>, %b: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
    %j = tt.join %a, %b : tensor<4xi32> -> tensor<4x2xi32>
    %s:2 = tt.split %j : tensor<4x2xi32> -> tensor<4xi32>
    tt.return %s#0, %s#1 : tensor<4xi32>, tensor<4xi32>
  }

  tt.func public @tgt(%a: tensor<4xi32>, %b: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
    tt.return %b, %a : tensor<4xi32>, tensor<4xi32>
  }
}
