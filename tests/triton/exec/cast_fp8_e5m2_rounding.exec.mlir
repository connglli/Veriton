// Upstream Triton executable test: python/test/unit/language/test_core.py (test_cast_fp8_rounding)
// Verifies f32 -> f8E5M2 RTNE on [9, 11, 10, 1.9990234375, 2^-17, 3*2^-17, 7*2^-17, -2^-17]
// across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[9.0, 11.0, 10.0, 1.9990234375, 0x37000000, 0x37c00000, 0x38600000, 0xb7000000]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b0 #b10010 #b00), (fp #b0 #b10010 #b10), (fp #b0 #b10010 #b01), (fp #b0 #b10000 #b00), (_ +zero 5 3), (fp #b0 #b00000 #b10), (fp #b0 #b00001 #b00), (_ -zero 5 3)]
module {
  tt.func public @cast_f8e5_rtne(%x: tensor<8xf32>) -> tensor<8xf8E5M2> {
    %r = tt.fp_to_fp %x, rounding = rtne : tensor<8xf32> -> tensor<8xf8E5M2>
    tt.return %r : tensor<8xf8E5M2>
  }
}
