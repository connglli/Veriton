// Upstream Triton regression: python/test/unit/language/test_core.py (test_shift_op)
// Arithmetic right shift (shrsi) sign-extends negative values; lowering to logical shrui miscompiles.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<4xi32>, %s: tensor<4xi32>) -> tensor<4xi32> {
    %m = arith.constant dense<31> : tensor<4xi32>
    %sh = arith.andi %s, %m : tensor<4xi32>
    %r = arith.shrsi %x, %sh : tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func public @tgt(%x: tensor<4xi32>, %s: tensor<4xi32>) -> tensor<4xi32> {
    %m = arith.constant dense<31> : tensor<4xi32>
    %sh = arith.andi %s, %m : tensor<4xi32>
    %r = arith.shrui %x, %sh : tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
}
