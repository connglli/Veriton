// Upstream Triton executable test: python/test/unit/language/test_core.py (issue #3370)
// Verifies OCP f8E4M3FN IEEE tt.dot accumulation to f32 across veriton-exec and veriton-eval.
// TEST-ARGS: --arg=0="[0x38, 0x40, 0x44, 0x48]" --arg=1="[0x38, 0x00, 0x3c, 0x40]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b0 #x81 #b00000000000000000000000), (fp #b0 #x81 #b00000000000000000000000), (fp #b0 #x82 #b00100000000000000000000), (fp #b0 #x82 #b00000000000000000000000)]
module {
  tt.func public @dot_fp8e4(%a: tensor<2x2xf8E4M3FN>, %b: tensor<2x2xf8E4M3FN>) -> tensor<2x2xf32> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %c = tt.dot %a, %b, %z, inputPrecision = ieee : tensor<2x2xf8E4M3FN> * tensor<2x2xf8E4M3FN> -> tensor<2x2xf32>
    tt.return %c : tensor<2x2xf32>
  }
}
