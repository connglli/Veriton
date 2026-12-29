// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_matmul.py (frontend-emitted i8x32 dot on sm80)
// REQUIRES: triton-python
// RUN: %triton-exec --compile-only --profile=sm80 %s | grep -q "COMPILED profile=sm80"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_dot_i8_32(%a_ptr: !tt.ptr<i8>, %b_ptr: !tt.ptr<i8>, %c_ptr: !tt.ptr<i32>) attributes {noinline = false} {
    %cst = arith.constant dense<16> : tensor<16x1xi32>
    %c = arith.constant dense<0> : tensor<16x16xi32>
    %b = arith.constant dense<16> : tensor<32x1xi32>
    %a = arith.constant dense<32> : tensor<16x1xi32>
    %rm = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %rm_0 = tt.expand_dims %rm {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %rk = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %rk_1 = tt.expand_dims %rk {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %a_2 = arith.muli %rm_0, %a : tensor<16x1xi32>
    %a_3 = tt.splat %a_ptr : !tt.ptr<i8> -> tensor<16x1x!tt.ptr<i8>>
    %a_4 = tt.addptr %a_3, %a_2 : tensor<16x1x!tt.ptr<i8>>, tensor<16x1xi32>
    %a_5 = tt.broadcast %a_4 : tensor<16x1x!tt.ptr<i8>> -> tensor<16x32x!tt.ptr<i8>>
    %a_6 = tt.broadcast %rk_1 : tensor<1x32xi32> -> tensor<16x32xi32>
    %a_7 = tt.addptr %a_5, %a_6 : tensor<16x32x!tt.ptr<i8>>, tensor<16x32xi32>
    %a_8 = tt.load %a_7 : tensor<16x32x!tt.ptr<i8>>
    %rk2 = tt.expand_dims %rk {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %rn = tt.expand_dims %rm {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %b_9 = arith.muli %rk2, %b : tensor<32x1xi32>
    %b_10 = tt.splat %b_ptr : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
    %b_11 = tt.addptr %b_10, %b_9 : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
    %b_12 = tt.broadcast %b_11 : tensor<32x1x!tt.ptr<i8>> -> tensor<32x16x!tt.ptr<i8>>
    %b_13 = tt.broadcast %rn : tensor<1x16xi32> -> tensor<32x16xi32>
    %b_14 = tt.addptr %b_12, %b_13 : tensor<32x16x!tt.ptr<i8>>, tensor<32x16xi32>
    %b_15 = tt.load %b_14 : tensor<32x16x!tt.ptr<i8>>
    %c_16 = tt.dot %a_8, %b_15, %c, inputPrecision = tf32 : tensor<16x32xi8> * tensor<32x16xi8> -> tensor<16x16xi32>
    %0 = arith.muli %rm_0, %cst : tensor<16x1xi32>
    %1 = tt.splat %c_ptr : !tt.ptr<i32> -> tensor<16x1x!tt.ptr<i32>>
    %2 = tt.addptr %1, %0 : tensor<16x1x!tt.ptr<i32>>, tensor<16x1xi32>
    %3 = tt.broadcast %2 : tensor<16x1x!tt.ptr<i32>> -> tensor<16x16x!tt.ptr<i32>>
    %4 = tt.broadcast %rn : tensor<1x16xi32> -> tensor<16x16xi32>
    %5 = tt.addptr %3, %4 : tensor<16x16x!tt.ptr<i32>>, tensor<16x16xi32>
    tt.store %5, %c_16 : tensor<16x16x!tt.ptr<i32>>
    tt.return
  }
}
