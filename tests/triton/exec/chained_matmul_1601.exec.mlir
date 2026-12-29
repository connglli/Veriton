// Upstream Triton executable regression: python/test/regression/test_functional_regressions.py
// (test_chained_matmul, issue #1601).
// Computes einsum('MK,NK->MN', a, b) then einsum('MN,NK->MK', inter, c) with intermediate masking,
// verified across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[1.0, 1.0, 0.0, 1.0]" --arg=1="[1.0, 0.0, 1.0, 1.0]" --arg=2="[1.0, 1.0, 1.0, 0.0]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b0 #b10000 #b1000000000), (fp #b0 #b01111 #b0000000000), (fp #b0 #b01111 #b0000000000), (_ +zero 5 11)]
module {
  tt.func public @chained_matmul(%a: tensor<2x2xf16>, %b: tensor<2x2xf16>, %c: tensor<2x2xf16>) -> tensor<2x2xf16> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %bt = tt.trans %b {order = array<i32: 1, 0>} : tensor<2x2xf16> -> tensor<2x2xf16>
    %inter = tt.dot %a, %bt, %z, inputPrecision = ieee : tensor<2x2xf16> * tensor<2x2xf16> -> tensor<2x2xf32>
    %i16 = arith.truncf %inter : tensor<2x2xf32> to tensor<2x2xf16>
    %acc = tt.dot %i16, %c, %z, inputPrecision = ieee : tensor<2x2xf16> * tensor<2x2xf16> -> tensor<2x2xf32>
    %out = arith.truncf %acc : tensor<2x2xf32> to tensor<2x2xf16>
    tt.return %out : tensor<2x2xf16>
  }
}
