// Regression test for negative start in tt.make_range (signed comparison bug fix).
module {
  tt.func public @src() -> tensor<4xi32> {
    %r = tt.make_range {start = -2 : i32, end = 2 : i32} : tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
  tt.func public @tgt() -> tensor<4xi32> {
    %c = arith.constant dense<[-2, -1, 0, 1]> : tensor<4xi32>
    tt.return %c : tensor<4xi32>
  }
}
