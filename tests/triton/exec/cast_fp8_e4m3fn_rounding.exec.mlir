// Upstream Triton executable test: python/test/unit/language/test_core.py (test_cast_fp8_rounding)
// Verifies f32 -> f8E4M3FN RTNE on [1.0625, 1.1875, 1.125, 1.97, 2^-10, 3*2^-10, 15*2^-10, -2^-10]
// across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[1.0625, 1.1875, 1.125, 1.97, 0x3a800000, 0x3b400000, 0x3c700000, 0xba800000]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#x38, #x3a, #x39, #x40, #x00, #x02, #x08, #x80]
module {
  tt.func public @cast_f8e4_rtne(%x: tensor<8xf32>) -> tensor<8xf8E4M3FN> {
    %r = tt.fp_to_fp %x, rounding = rtne : tensor<8xf32> -> tensor<8xf8E4M3FN>
    tt.return %r : tensor<8xf8E4M3FN>
  }
}
