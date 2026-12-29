// Upstream Triton regression: test/Triton/combine.mlir (@test_nested_transpose)
// Composing trans([1, 0, 2]) followed by trans([2, 1, 0]) yields order [2, 0, 1];
// reversing the permutation composition to [1, 2, 0] miscompiles.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<2x2x2xi32>) -> tensor<2x2x2xi32> {
    %a = tt.trans %x {order = array<i32: 1, 0, 2>} : tensor<2x2x2xi32> -> tensor<2x2x2xi32>
    %b = tt.trans %a {order = array<i32: 2, 1, 0>} : tensor<2x2x2xi32> -> tensor<2x2x2xi32>
    tt.return %b : tensor<2x2x2xi32>
  }

  tt.func public @tgt(%x: tensor<2x2x2xi32>) -> tensor<2x2x2xi32> {
    %b = tt.trans %x {order = array<i32: 1, 2, 0>} : tensor<2x2x2xi32> -> tensor<2x2x2xi32>
    tt.return %b : tensor<2x2x2xi32>
  }
}
