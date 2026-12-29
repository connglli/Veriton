// Upstream Triton regression: test/Triton/combine.mlir (@test_not_combine_select_volatile_masked_load_multi_use)
// Duplicating a volatile load when rewriting select(cond, volatile_load, other) violates volatile semantics.
// ERROR: Value mismatch
module {
  tt.func public @src(%ptr: tensor<4x!tt.ptr<f32>>, %cond: tensor<4xi1>, %other: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %ld = tt.load %ptr {isVolatile = true} : tensor<4x!tt.ptr<f32>>
    %sel = arith.select %cond, %ld, %other : tensor<4xi1>, tensor<4xf32>
    tt.return %sel, %ld : tensor<4xf32>, tensor<4xf32>
  }

  tt.func public @tgt(%ptr: tensor<4x!tt.ptr<f32>>, %cond: tensor<4xi1>, %other: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %sel = tt.load %ptr, %cond, %other {isVolatile = true} : tensor<4x!tt.ptr<f32>>
    %ld = tt.load %ptr {isVolatile = true} : tensor<4x!tt.ptr<f32>>
    tt.return %sel, %ld : tensor<4xf32>, tensor<4xf32>
  }
}
