// Upstream Triton regression: test/Triton/combine.mlir (@test_combine_select_masked_load_fail_pattern)
// select(cond1, load(ptr, splat(cond0), 0), 0) must not drop select when cond1 != cond0.
// ERROR: Value mismatch
module {
  tt.func public @src(%ptr: tensor<4x!tt.ptr<i32>>, %cond0: i1, %cond1: i1) -> tensor<4xi32> {
    %z = arith.constant dense<0> : tensor<4xi32>
    %m0 = tt.splat %cond0 : i1 -> tensor<4xi1>
    %ld = tt.load %ptr, %m0, %z : tensor<4x!tt.ptr<i32>>
    %res = arith.select %cond1, %ld, %z : tensor<4xi32>
    tt.return %res : tensor<4xi32>
  }

  tt.func public @tgt(%ptr: tensor<4x!tt.ptr<i32>>, %cond0: i1, %cond1: i1) -> tensor<4xi32> {
    %z = arith.constant dense<0> : tensor<4xi32>
    %m0 = tt.splat %cond0 : i1 -> tensor<4xi1>
    %ld = tt.load %ptr, %m0, %z : tensor<4x!tt.ptr<i32>>
    tt.return %ld : tensor<4xi32>
  }
}
