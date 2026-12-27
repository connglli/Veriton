// Forward scan and reverse scan differ on [0, 1, 2, 3].
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src() -> tensor<4xi32> {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %s = "tt.scan"(%r) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i32, %b: i32):
      %x = arith.addi %a, %b : i32
      tt.scan.return %x : i32
    }) : (tensor<4xi32>) -> tensor<4xi32>
    tt.return %s : tensor<4xi32>
  }
  tt.func public @tgt() -> tensor<4xi32> {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %s = "tt.scan"(%r) <{axis = 0 : i32, reverse = true}> ({
    ^bb0(%a: i32, %b: i32):
      %x = arith.addi %a, %b : i32
      tt.scan.return %x : i32
    }) : (tensor<4xi32>) -> tensor<4xi32>
    tt.return %s : tensor<4xi32>
  }
}
