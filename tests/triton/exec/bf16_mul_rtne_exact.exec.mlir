// Upstream Triton executable test: python/test/unit/language/test_core.py
// (test_bfloat16_mul_rounds_to_nearest_even).
// Checks exact bf16 RTNE products across veriton-exec and automatic veriton-eval cross-check.
// TEST-ARGS: --arg=0="[0x3f81, 0x3f81, 0xbf83, 0x4005]" --arg=1="[0x3f81, 0x3f83, 0x3f85, 0x3f87]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b0 #x7f #b0000010), (fp #b0 #x7f #b0000100), (fp #b1 #x7f #b0001000), (fp #b0 #x80 #b0001100)]
module {
  tt.func public @bf16_mul_rtne(%x: tensor<4xbf16>, %y: tensor<4xbf16>) -> tensor<4xbf16> {
    %z = arith.mulf %x, %y : tensor<4xbf16>
    tt.return %z : tensor<4xbf16>
  }
}
