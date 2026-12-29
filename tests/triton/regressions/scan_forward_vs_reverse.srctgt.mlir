// Upstream Triton regression: python/test/unit/language/test_core.py (test_scan_1d)
// Forward vs reverse associative scan (reverse = false vs reverse = true) produces reversed prefixes.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<4xi32>) -> tensor<4xi32> {
    %r = "tt.scan"(%x) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.scan.return %s : i32
    }) : (tensor<4xi32>) -> tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func public @tgt(%x: tensor<4xi32>) -> tensor<4xi32> {
    %r = "tt.scan"(%x) <{axis = 0 : i32, reverse = true}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.scan.return %s : i32
    }) : (tensor<4xi32>) -> tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
}
