// Upstream Triton regression: test/Triton/canonicalize.mlir (@load_false_mask_with_other)
// A load with an all-false mask and an explicit `other` must fold to `other`, not 0.0.
// ERROR: Value mismatch
module {
  tt.func public @src(%ptr: tensor<4x!tt.ptr<f32>>, %other: tensor<4xf32>) -> tensor<4xf32> {
    %f = arith.constant dense<false> : tensor<4xi1>
    %v = tt.load %ptr, %f, %other : tensor<4x!tt.ptr<f32>>
    tt.return %v : tensor<4xf32>
  }

  tt.func public @tgt(%ptr: tensor<4x!tt.ptr<f32>>, %other: tensor<4xf32>) -> tensor<4xf32> {
    %z = arith.constant dense<0.0> : tensor<4xf32>
    tt.return %z : tensor<4xf32>
  }
}
