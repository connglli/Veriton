// Upstream Triton valid pass suite: test/Triton/canonicalize.mlir
// Verifies canonicalize across ptr_to_int/int_to_ptr round-trips, byte offsets, split/join, and fp8 neg-zero.
// RUN: %veriton-tv --passes=canonicalize %s | grep -q "0 incorrect transformations"
module {
  tt.func public @int_to_ptr_roundtrip(%ptr: tensor<4x!tt.ptr<f32>>) -> tensor<4x!tt.ptr<f32>> {
    %i = tt.ptr_to_int %ptr : tensor<4x!tt.ptr<f32>> -> tensor<4xi64>
    %r = tt.int_to_ptr %i : tensor<4xi64> -> tensor<4x!tt.ptr<f32>>
    tt.return %r : tensor<4x!tt.ptr<f32>>
  }

  tt.func public @int_to_ptr_diff_type(%ptr: !tt.ptr<f32>) -> !tt.ptr<f16> {
    %i = tt.ptr_to_int %ptr : !tt.ptr<f32> -> i64
    %r = tt.int_to_ptr %i : i64 -> !tt.ptr<f16>
    tt.return %r : !tt.ptr<f16>
  }

  tt.func public @int_to_ptr_const_offset_f32(%base: tensor<4x!tt.ptr<f32>>) -> tensor<4x!tt.ptr<f32>> {
    %off = arith.constant dense<16> : tensor<4xi64>
    %pi = tt.ptr_to_int %base : tensor<4x!tt.ptr<f32>> -> tensor<4xi64>
    %sum = arith.addi %pi, %off : tensor<4xi64>
    %res = tt.int_to_ptr %sum : tensor<4xi64> -> tensor<4x!tt.ptr<f32>>
    tt.return %res : tensor<4x!tt.ptr<f32>>
  }

  tt.func public @int_to_ptr_indivisible_kept(%base: tensor<4x!tt.ptr<f32>>) -> tensor<4x!tt.ptr<f32>> {
    %off = arith.constant dense<7> : tensor<4xi64>
    %pi = tt.ptr_to_int %base : tensor<4x!tt.ptr<f32>> -> tensor<4xi64>
    %sum = arith.addi %pi, %off : tensor<4xi64>
    %res = tt.int_to_ptr %sum : tensor<4xi64> -> tensor<4x!tt.ptr<f32>>
    tt.return %res : tensor<4x!tt.ptr<f32>>
  }

  tt.func public @split_join_roundtrip(%a: tensor<4x2xf32>, %b: tensor<4x2xf32>) -> (tensor<4x2xf32>, tensor<4x2xf32>) {
    %j = tt.join %a, %b : tensor<4x2xf32> -> tensor<4x2x2xf32>
    %o:2 = tt.split %j : tensor<4x2x2xf32> -> tensor<4x2xf32>
    tt.return %o#0, %o#1 : tensor<4x2xf32>, tensor<4x2xf32>
  }

  tt.func public @join_split_roundtrip(%x: tensor<4x2x2xf32>) -> tensor<4x2x2xf32> {
    %s:2 = tt.split %x : tensor<4x2x2xf32> -> tensor<4x2xf32>
    %j = tt.join %s#0, %s#1 : tensor<4x2xf32> -> tensor<4x2x2xf32>
    tt.return %j : tensor<4x2x2xf32>
  }

  tt.func public @fp8_neg_zero_fold() -> tensor<4xf8E4M3FN> {
    %nz = arith.constant dense<-0.0> : tensor<4xf32>
    %r = tt.fp_to_fp %nz, rounding = rtne : tensor<4xf32> -> tensor<4xf8E4M3FN>
    tt.return %r : tensor<4xf8E4M3FN>
  }
}
