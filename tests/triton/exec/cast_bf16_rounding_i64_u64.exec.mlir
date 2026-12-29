// Upstream Triton executable test: python/test/unit/language/test_core.py (test_cast_bf16_rounding)
// Verifies single-rounding i64/u64 -> bf16 at midpoint 2^62 + 2^54 +/- 1 (no double rounding via f32)
// across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[4629700416936869887, 4629700416936869888, 4629700416936869889, 4665729213955833856]" --arg=1="[4629700416936869887, 4629700416936869888, 4629700416936869889, -1]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b0 #xbd #b0000000), (fp #b0 #xbd #b0000000), (fp #b0 #xbd #b0000001), (fp #b0 #xbd #b0000010)]
// CHECK: ret_1 = [(fp #b0 #xbd #b0000000), (fp #b0 #xbd #b0000000), (fp #b0 #xbd #b0000001), (fp #b0 #xbf #b0000000)]
module {
  tt.func public @cast_bf16_i64_u64(%xs: tensor<4xi64>, %xu: tensor<4xi64>) -> (tensor<4xbf16>, tensor<4xbf16>) {
    %r0 = arith.sitofp %xs : tensor<4xi64> to tensor<4xbf16>
    %r1 = arith.uitofp %xu : tensor<4xi64> to tensor<4xbf16>
    tt.return %r0, %r1 : tensor<4xbf16>, tensor<4xbf16>
  }
}
