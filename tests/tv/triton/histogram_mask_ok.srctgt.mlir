// Sound: masked histogram counts only active elements.
module {
  tt.func public @src() -> tensor<4xi32> {
    %v = arith.constant dense<[0, 0, 1, 2]> : tensor<4xi32>
    %m = arith.constant dense<[true, false, true, true]> : tensor<4xi1>
    %h = tt.histogram %v, %m : tensor<4xi32> -> tensor<4xi32>
    tt.return %h : tensor<4xi32>
  }
  tt.func public @tgt() -> tensor<4xi32> {
    %exp = arith.constant dense<[1, 1, 1, 0]> : tensor<4xi32>
    tt.return %exp : tensor<4xi32>
  }
}
