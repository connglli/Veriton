// Upstream Triton pass test: test/Triton/canonicalize.mlir (chunks 23,24,25,26,27)
// RUN: %veriton-tv --smt-to=5000 --passes=canonicalize %s | grep -q "0 incorrect transformations"
module {
tt.func @no_canonicalize_non_constant_offset(%base: tensor<128x!tt.ptr<f32>>, %offset: tensor<128xi64>) -> tensor<128x!tt.ptr<f32>> {
  %ptr_as_int = tt.ptr_to_int %base : tensor<128x!tt.ptr<f32>> -> tensor<128xi64>
  %offset_ptr_int = arith.addi %ptr_as_int, %offset : tensor<128xi64>
  %result = tt.int_to_ptr %offset_ptr_int : tensor<128xi64> -> tensor<128x!tt.ptr<f32>>
  tt.return %result : tensor<128x!tt.ptr<f32>>
}

tt.func @no_canonicalize_indivisible_offset(%base: tensor<128x!tt.ptr<f32>>) -> tensor<128x!tt.ptr<f32>> {
  %byte_offset = arith.constant dense<7> : tensor<128xi64>
  %ptr_as_int = tt.ptr_to_int %base : tensor<128x!tt.ptr<f32>> -> tensor<128xi64>
  %offset_ptr_int = arith.addi %ptr_as_int, %byte_offset : tensor<128xi64>
  %result = tt.int_to_ptr %offset_ptr_int : tensor<128xi64> -> tensor<128x!tt.ptr<f32>>
  tt.return %result : tensor<128x!tt.ptr<f32>>
}

tt.func @split_join(%a: tensor<8x4xf32>, %b: tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<8x4xf32>) {
  %j = tt.join %a, %b : tensor<8x4xf32> -> tensor<8x4x2xf32>
  %o:2 = tt.split %j : tensor<8x4x2xf32> -> tensor<8x4xf32>
  tt.return %o#0, %o#1 : tensor<8x4xf32>, tensor<8x4xf32>
}

tt.func @join_split(%x: tensor<8x4x2xf32>) -> tensor<8x4x2xf32> {
  %s:2 = tt.split %x : tensor<8x4x2xf32> -> tensor<8x4xf32>
  %j = tt.join %s#0, %s#1 : tensor<8x4xf32> -> tensor<8x4x2xf32>
  tt.return %j : tensor<8x4x2xf32>
}

tt.func @split_join_folds_through_discardable_attr(%a: tensor<8x4xf32>, %b: tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<8x4xf32>) {
  %j = tt.join %a, %b : tensor<8x4xf32> -> tensor<8x4x2xf32>
  %o:2 = tt.split %j {async_task_id = array<i32: 0>} : tensor<8x4x2xf32> -> tensor<8x4xf32>
  tt.return %o#0, %o#1 : tensor<8x4xf32>, tensor<8x4xf32>
}
}
