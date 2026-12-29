// Upstream Triton regression: python/test/unit/language/test_core.py (test_scan_dtype)
// Scanning in i8 before widening to i32 overflows when partial sums exceed 127.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<4xi8>) -> tensor<4xi32> {
    %w = arith.extsi %x : tensor<4xi8> to tensor<4xi32>
    %r = "tt.scan"(%w) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.scan.return %s : i32
    }) : (tensor<4xi32>) -> tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func public @tgt(%x: tensor<4xi8>) -> tensor<4xi32> {
    %r8 = "tt.scan"(%x) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i8, %b: i8):
      %s = arith.addi %a, %b : i8
      tt.scan.return %s : i8
    }) : (tensor<4xi8>) -> tensor<4xi8>
    %r = arith.extsi %r8 : tensor<4xi8> to tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
}
