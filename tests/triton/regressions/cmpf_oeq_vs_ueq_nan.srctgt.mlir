// Upstream Triton regression: python/test/unit/language/test_core.py (test_compare_op)
// Ordered vs unordered float comparison (oeq vs ueq) disagrees on NaN operands.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xi1> {
    %c = arith.cmpf oeq, %x, %y : tensor<4xf32>
    tt.return %c : tensor<4xi1>
  }

  tt.func public @tgt(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xi1> {
    %c = arith.cmpf ueq, %x, %y : tensor<4xf32>
    tt.return %c : tensor<4xi1>
  }
}
