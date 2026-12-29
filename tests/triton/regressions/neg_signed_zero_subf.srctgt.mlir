// Upstream Triton regression: python/test/unit/language/test_core.py (test_neg_preserves_signed_zero)
// arith.negf flips +0.0 to -0.0; rewriting -x as (0.0 - x) yields +0.0 on +0.0.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<2xf32>) -> tensor<2xf32> {
    %y = arith.negf %x : tensor<2xf32>
    tt.return %y : tensor<2xf32>
  }

  tt.func public @tgt(%x: tensor<2xf32>) -> tensor<2xf32> {
    %z = arith.constant dense<0.0> : tensor<2xf32>
    %y = arith.subf %z, %x : tensor<2xf32>
    tt.return %y : tensor<2xf32>
  }
}
