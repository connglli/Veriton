// Upstream Triton regression: python/test/unit/language/test_core.py (test_cdiv)
// Signed ceiling division (ceildivsi) and unsigned ceiling division (ceildivui) disagree on negative inputs.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<4xi32>, %y: tensor<4xi32>) -> tensor<4xi32> {
    %c1 = arith.constant dense<1> : tensor<4xi32>
    %c0 = arith.constant dense<0> : tensor<4xi32>
    %pos = arith.cmpi sgt, %y, %c0 : tensor<4xi32>
    %d = arith.select %pos, %y, %c1 : tensor<4xi1>, tensor<4xi32>
    %q = arith.ceildivsi %x, %d : tensor<4xi32>
    tt.return %q : tensor<4xi32>
  }

  tt.func public @tgt(%x: tensor<4xi32>, %y: tensor<4xi32>) -> tensor<4xi32> {
    %c1 = arith.constant dense<1> : tensor<4xi32>
    %c0 = arith.constant dense<0> : tensor<4xi32>
    %pos = arith.cmpi sgt, %y, %c0 : tensor<4xi32>
    %d = arith.select %pos, %y, %c1 : tensor<4xi1>, tensor<4xi32>
    %q = arith.ceildivui %x, %d : tensor<4xi32>
    tt.return %q : tensor<4xi32>
  }
}
