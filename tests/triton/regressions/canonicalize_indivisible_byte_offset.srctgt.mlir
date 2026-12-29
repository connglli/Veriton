// Upstream Triton regression: test/Triton/canonicalize.mlir (@no_canonicalize_indivisible_offset)
// int_to_ptr(ptr_to_int(base) + 7) for f32 (4-byte elements) cannot be folded to addptr(base, 1).
// ERROR: Value mismatch
module {
  tt.func public @src(%base: tensor<4x!tt.ptr<f32>>) -> tensor<4x!tt.ptr<f32>> {
    %c7 = arith.constant dense<7> : tensor<4xi64>
    %pi = tt.ptr_to_int %base : tensor<4x!tt.ptr<f32>> -> tensor<4xi64>
    %sum = arith.addi %pi, %c7 : tensor<4xi64>
    %res = tt.int_to_ptr %sum : tensor<4xi64> -> tensor<4x!tt.ptr<f32>>
    tt.return %res : tensor<4x!tt.ptr<f32>>
  }

  tt.func public @tgt(%base: tensor<4x!tt.ptr<f32>>) -> tensor<4x!tt.ptr<f32>> {
    %c1 = arith.constant dense<1> : tensor<4xi64>
    %res = tt.addptr %base, %c1 : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
    tt.return %res : tensor<4x!tt.ptr<f32>>
  }
}
