// Upstream Triton regression: python/test/unit/language/test_core.py (test_clamp)
// tt.clampf with propagateNan = all must propagate NaNs; lowering to propagateNan = none drops them.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<4xf32>, %lo: tensor<4xf32>, %hi: tensor<4xf32>) -> tensor<4xf32> {
    %r = tt.clampf %x, %lo, %hi, propagateNan = all : tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }

  tt.func public @tgt(%x: tensor<4xf32>, %lo: tensor<4xf32>, %hi: tensor<4xf32>) -> tensor<4xf32> {
    %r = tt.clampf %x, %lo, %hi, propagateNan = none : tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }
}
