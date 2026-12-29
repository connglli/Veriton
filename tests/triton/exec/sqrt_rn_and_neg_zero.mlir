// Upstream Triton executable tests: python/test/unit/language/test_core.py
// (test_sqrt_rn_special_values & test_neg_preserves_signed_zero).
// Verifies sqrt_rn across +0, -0, min_subnormal, tiny, 4.0, +inf, -inf, -1.0
// and negf preserving signed zero on both veriton-eval and veriton-exec.
// RUN: %veriton-eval --eval --cex-full --func=sqrt_rn_special --arg=0="[0.0,-0.0,0x00000001,0x00800000,4.0,0x7f800000,0xff800000,-1.0]" %s | grep -qF "0 (0x0), -0 (0x80000000), 3.74339207E-23 (0x1a3504f3), 1.08420217E-19 (0x20000000), 2 (0x40000000), +Inf (0x7f800000), NaN (0x7fc00000), NaN (0x7fc00000)"
// RUN: %veriton-eval --eval --func=neg_signed_zero --arg=0="[0.0,-0.0]" %s | grep -q "\[-0 (0x80000000), 0 (0x0)\]"
// RUN: %veriton-exec --func=neg_signed_zero --arg=0="[0.0,-0.0]" %s | grep -q "ret_0 = \[(_ -zero 8 24), (_ +zero 8 24)\]"
// RUN: %veriton-exec --func=sqrt_rn_special --arg=0="[0.0,-0.0,0x00000001,0x00800000,4.0,0x7f800000,0xff800000,-1.0]" %s | grep -q "(_ +zero 8 24), (_ -zero 8 24)"
module {
  tt.func public @sqrt_rn_special(%x: tensor<8xf32>) -> tensor<8xf32> {
    %y = tt.precise_sqrt %x : tensor<8xf32>
    tt.return %y : tensor<8xf32>
  }

  tt.func public @neg_signed_zero(%x: tensor<2xf32>) -> tensor<2xf32> {
    %y = arith.negf %x : tensor<2xf32>
    tt.return %y : tensor<2xf32>
  }
}
