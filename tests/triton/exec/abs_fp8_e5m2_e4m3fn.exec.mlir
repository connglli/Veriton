// Upstream Triton executable test: python/test/unit/language/test_core.py (test_abs_fp8)
// Verifies math.absf clears the sign bit on f8E5M2 and f8E4M3FN finite, -0.0, -inf, and -NaN values
// across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[0x80, 0xbc, 0xfc, 0xff]" --arg=1="[0x80, 0xb8, 0xfe, 0xff]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(_ +zero 5 3), (fp #b0 #b01111 #b00), (_ +oo 5 3), (_ NaN 5 3)]
// CHECK: ret_1 = [#x00, #x38, #x7e, #x7f]
module {
  tt.func public @abs_fp8(%a: tensor<4xf8E5M2>, %b: tensor<4xf8E4M3FN>) -> (tensor<4xf8E5M2>, tensor<4xf8E4M3FN>) {
    %ra = math.absf %a : tensor<4xf8E5M2>
    %rb = math.absf %b : tensor<4xf8E4M3FN>
    tt.return %ra, %rb : tensor<4xf8E5M2>, tensor<4xf8E4M3FN>
  }
}
