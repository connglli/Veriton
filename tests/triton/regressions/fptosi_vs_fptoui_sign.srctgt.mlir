// Upstream Triton regression: python/test/unit/language/test_core.py
// Signed vs unsigned float-to-int conversion (fptosi vs fptoui) produces poison/wrong bits on negatives.
// ERROR: Target is more poisonous
module {
  tt.func public @src(%x: tensor<4xf32>) -> tensor<4xi32> {
    %y = arith.fptosi %x : tensor<4xf32> to tensor<4xi32>
    tt.return %y : tensor<4xi32>
  }

  tt.func public @tgt(%x: tensor<4xf32>) -> tensor<4xi32> {
    %y = arith.fptoui %x : tensor<4xf32> to tensor<4xi32>
    tt.return %y : tensor<4xi32>
  }
}
