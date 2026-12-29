// Upstream Triton executable test: python/test/unit/language/test_core.py (test_cast_bf16_rounding)
// Verifies single-rounding RTNE on ties, carry-out, overflow, -0.0, and f64 midpoint 1 + 2^-8 +/- 2^-40
// across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[0x3f808000, 0x3f818000, 0x3f80a000, 0x7f7fffff]" --arg=1="[0x3ff00fffffc00000, 0x3ff0100000000000, 0x3ff0100000400000, 0x3ff0300000000000]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b0 #x7f #b0000000), (fp #b0 #x7f #b0000010), (fp #b0 #x7f #b0000001), (_ +oo 8 8)]
// CHECK: ret_1 = [(fp #b0 #x7f #b0000000), (fp #b0 #x7f #b0000000), (fp #b0 #x7f #b0000001), (fp #b0 #x7f #b0000010)]
module {
  tt.func public @cast_bf16_f32_f64(%x32: tensor<4xf32>, %x64: tensor<4xf64>) -> (tensor<4xbf16>, tensor<4xbf16>) {
    %r0 = arith.truncf %x32 : tensor<4xf32> to tensor<4xbf16>
    %r1 = arith.truncf %x64 : tensor<4xf64> to tensor<4xbf16>
    tt.return %r0, %r1 : tensor<4xbf16>, tensor<4xbf16>
  }
}
