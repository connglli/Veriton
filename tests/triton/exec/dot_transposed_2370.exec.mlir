// Upstream Triton executable regression: python/test/unit/language/test_core.py (issue #2370)
// Verifies all 4 transposed operand combinations (A*B, A^T*B, A*B^T, A^T*B^T) across veriton-exec + veriton-eval.
// TEST-ARGS: --arg=0="[1.0, 2.0, 3.0, 4.0]" --arg=1="[1.0, 0.0, 2.0, 1.0]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b0 #x81 #b01000000000000000000000), (fp #b0 #x80 #b00000000000000000000000), (fp #b0 #x82 #b01100000000000000000000), (fp #b0 #x81 #b00000000000000000000000)]
// CHECK: ret_1 = [(fp #b0 #x81 #b11000000000000000000000), (fp #b0 #x80 #b10000000000000000000000), (fp #b0 #x82 #b01000000000000000000000), (fp #b0 #x81 #b00000000000000000000000)]
// CHECK: ret_2 = [(fp #b0 #x7f #b00000000000000000000000), (fp #b0 #x81 #b00000000000000000000000), (fp #b0 #x80 #b10000000000000000000000), (fp #b0 #x82 #b01000000000000000000000)]
// CHECK: ret_3 = [(fp #b0 #x7f #b00000000000000000000000), (fp #b0 #x81 #b01000000000000000000000), (fp #b0 #x80 #b00000000000000000000000), (fp #b0 #x82 #b00000000000000000000000)]
module {
  tt.func public @dot_transposed_all(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>) -> (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>) {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %at = tt.trans %a {order = array<i32: 1, 0>} : tensor<2x2xf32> -> tensor<2x2xf32>
    %bt = tt.trans %b {order = array<i32: 1, 0>} : tensor<2x2xf32> -> tensor<2x2xf32>
    %c00 = tt.dot %a, %b, %z, inputPrecision = ieee : tensor<2x2xf32> * tensor<2x2xf32> -> tensor<2x2xf32>
    %c10 = tt.dot %at, %b, %z, inputPrecision = ieee : tensor<2x2xf32> * tensor<2x2xf32> -> tensor<2x2xf32>
    %c01 = tt.dot %a, %bt, %z, inputPrecision = ieee : tensor<2x2xf32> * tensor<2x2xf32> -> tensor<2x2xf32>
    %c11 = tt.dot %at, %bt, %z, inputPrecision = ieee : tensor<2x2xf32> * tensor<2x2xf32> -> tensor<2x2xf32>
    tt.return %c00, %c10, %c01, %c11 : tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>
  }
}
