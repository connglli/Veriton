// Upstream Triton regression: python/test/unit/language/test_core.py (test_floordiv)
// Triton // uses truncating signed division (arith.divsi); lowering to arith.floordivsi
// produces wrong quotients on negative dividends (e.g. -7 // 3: -2 vs -3).
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<4xi32>, %y: tensor<4xi32>) -> tensor<4xi32> {
    %q = arith.divsi %x, %y : tensor<4xi32>
    tt.return %q : tensor<4xi32>
  }

  tt.func public @tgt(%x: tensor<4xi32>, %y: tensor<4xi32>) -> tensor<4xi32> {
    %q = arith.floordivsi %x, %y : tensor<4xi32>
    tt.return %q : tensor<4xi32>
  }
}
