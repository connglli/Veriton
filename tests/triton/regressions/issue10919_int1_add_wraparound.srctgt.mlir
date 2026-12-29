// Upstream Triton regression: python/test/unit/language/test_core.py (issue #10919)
// i1 addition wraps mod 2 (true + true == false); saturating via ori miscompiles.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<4xi1>, %y: tensor<4xi1>) -> tensor<4xi1> {
    %z = arith.addi %x, %y : tensor<4xi1>
    tt.return %z : tensor<4xi1>
  }

  tt.func public @tgt(%x: tensor<4xi1>, %y: tensor<4xi1>) -> tensor<4xi1> {
    %z = arith.ori %x, %y : tensor<4xi1>
    tt.return %z : tensor<4xi1>
  }
}
