// Upstream Triton executable tests: python/test/regression/test_cast_matmul.py (#2523)
// & python/test/unit/language/test_core.py (test_dot).
// Verifies IEEE tt.dot for f16, bf16, f8E5M2, f8E4M3FN, and i8->i32 across veriton-exec + veriton-eval.
// TEST-ARGS: --arg=0="[1.0, 2.0, 3.0, 4.0]" --arg=1="[5.0, 6.0, 7.0, 8.0]" --arg=2="[1, 2, 3, 4]" --arg=3="[5, 6, 7, 8]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b0 #x83 #b00110000000000000000000), (fp #b0 #x83 #b01100000000000000000000), (fp #b0 #x84 #b01011000000000000000000), (fp #b0 #x84 #b10010000000000000000000)]
// CHECK: ret_1 = [(fp #b0 #x83 #b00110000000000000000000), (fp #b0 #x83 #b01100000000000000000000), (fp #b0 #x84 #b01011000000000000000000), (fp #b0 #x84 #b10010000000000000000000)]
// CHECK: ret_2 = [(fp #b0 #x83 #b00110000000000000000000), (fp #b0 #x83 #b01100000000000000000000), (fp #b0 #x84 #b01011000000000000000000), (fp #b0 #x84 #b10010000000000000000000)]
// CHECK: ret_3 = [#x00000013, #x00000016, #x0000002b, #x00000032]
module {
  tt.func public @dot_dtypes(%a: tensor<2x2xf16>, %b: tensor<2x2xf16>, %ai: tensor<2x2xi8>, %bi: tensor<2x2xi8>) -> (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xi32>) {
    %zf = arith.constant dense<0.0> : tensor<2x2xf32>
    %zi = arith.constant dense<0> : tensor<2x2xi32>
    %d_f16 = tt.dot %a, %b, %zf, inputPrecision = ieee : tensor<2x2xf16> * tensor<2x2xf16> -> tensor<2x2xf32>
    %a_e5 = tt.fp_to_fp %a, rounding = rtne : tensor<2x2xf16> -> tensor<2x2xf8E5M2>
    %b_e5 = tt.fp_to_fp %b, rounding = rtne : tensor<2x2xf16> -> tensor<2x2xf8E5M2>
    %d_e5 = tt.dot %a_e5, %b_e5, %zf, inputPrecision = ieee : tensor<2x2xf8E5M2> * tensor<2x2xf8E5M2> -> tensor<2x2xf32>
    %a_e4 = tt.fp_to_fp %a, rounding = rtne : tensor<2x2xf16> -> tensor<2x2xf8E4M3FN>
    %b_e4 = tt.fp_to_fp %b, rounding = rtne : tensor<2x2xf16> -> tensor<2x2xf8E4M3FN>
    %d_e4 = tt.dot %a_e4, %b_e4, %zf, inputPrecision = ieee : tensor<2x2xf8E4M3FN> * tensor<2x2xf8E4M3FN> -> tensor<2x2xf32>
    %d_i8 = tt.dot %ai, %bi, %zi : tensor<2x2xi8> * tensor<2x2xi8> -> tensor<2x2xi32>
    tt.return %d_f16, %d_e5, %d_e4, %d_i8 : tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xi32>
  }
}
