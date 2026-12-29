// Upstream Triton pass test: test/Triton/canonicalize.mlir (chunks 8,9,17,18,19,20,21,22)
// RUN: %veriton-tv --smt-to=5000 --passes=canonicalize %s | grep -q "0 incorrect transformations"
module {
tt.func @fold_addptr(%arg: tensor<64x64x!tt.ptr<f16>>) -> (tensor<64x64x!tt.ptr<f16>>) {
  %c0_i32 = arith.constant dense<0> : tensor<64x64xi32>
  %0 = tt.addptr %arg, %c0_i32 : tensor<64x64x!tt.ptr<f16>>, tensor<64x64xi32>
  tt.return %0 : tensor<64x64x!tt.ptr<f16>>
}

tt.func @fold_addptr_scalar(%arg: !tt.ptr<f16>) -> (!tt.ptr<f16>) {
  %c0_i32 = arith.constant 0 : i32
  %0 = tt.addptr %arg, %c0_i32 : !tt.ptr<f16>, i32
  tt.return %0 : !tt.ptr<f16>
}

tt.func @fold_broadcast_constant_pattern(%cst : f32) -> tensor<8x2xf32> {
    %const = arith.constant dense<1.0> : tensor<8x1xf32>
    %bst_out = tt.broadcast %const : tensor<8x1xf32> -> tensor<8x2xf32>

    tt.return %bst_out : tensor<8x2xf32>
}

tt.func @fold_transpose_constant() -> tensor<128x16xf32> {
    %cst = arith.constant dense<1.0> : tensor<16x128xf32>
    %r = tt.trans %cst {order = array<i32: 1, 0>} : tensor<16x128xf32> -> tensor<128x16xf32>
    tt.return %r : tensor<128x16xf32>
}

tt.func @canonicalize_int_to_ptr_of_ptr_to_int(%ptr: tensor<64x!tt.ptr<f32>>) -> tensor<64x!tt.ptr<f32>> {
  %int = tt.ptr_to_int %ptr : tensor<64x!tt.ptr<f32>> -> tensor<64xi64>
  %result = tt.int_to_ptr %int : tensor<64xi64> -> tensor<64x!tt.ptr<f32>>
  tt.return %result : tensor<64x!tt.ptr<f32>>
}

tt.func @canonicalize_int_to_ptr_of_ptr_to_int_with_different_ptr_type(%ptr: !tt.ptr<f32>) -> !tt.ptr<f16> {
  %int = tt.ptr_to_int %ptr : !tt.ptr<f32> -> i64
  %result = tt.int_to_ptr %int : i64 -> !tt.ptr<f16>
  tt.return %result : !tt.ptr<f16>
}

tt.func @canonicalize_int_to_ptr_with_constant_offset_f32(%base: tensor<128x!tt.ptr<f32>>) -> tensor<128x!tt.ptr<f32>> {
  %byte_offset = arith.constant dense<16> : tensor<128xi64>
  %ptr_as_int = tt.ptr_to_int %base : tensor<128x!tt.ptr<f32>> -> tensor<128xi64>
  %offset_ptr_int = arith.addi %ptr_as_int, %byte_offset : tensor<128xi64>
  %result = tt.int_to_ptr %offset_ptr_int : tensor<128xi64> -> tensor<128x!tt.ptr<f32>>
  tt.return %result : tensor<128x!tt.ptr<f32>>
}

tt.func @canonicalize_int_to_ptr_with_constant_offset_f16(%base: tensor<1024x!tt.ptr<f16>>) -> tensor<1024x!tt.ptr<f16>> {
  %byte_offset = arith.constant dense<32> : tensor<1024xi64>
  %ptr_as_int = tt.ptr_to_int %base : tensor<1024x!tt.ptr<f16>> -> tensor<1024xi64>
  %offset_ptr_int = arith.addi %ptr_as_int, %byte_offset : tensor<1024xi64>
  %result = tt.int_to_ptr %offset_ptr_int : tensor<1024xi64> -> tensor<1024x!tt.ptr<f16>>
  tt.return %result : tensor<1024x!tt.ptr<f16>>
}
}
