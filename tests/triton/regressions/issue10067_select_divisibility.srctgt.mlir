// Upstream Triton regression: test/Analysis/test-alignment.mlir (issue #10067)
// SelectOp must clamp divisibility when condConstancy is 1; claiming
// tt.divisibility = 8 on the selected tensor triggers UB on odd lanes.
// ERROR: Source is more defined than target
module {
  tt.func private @sink_div1(%x: tensor<8xi32> {tt.divisibility = 1 : i32}) -> tensor<8xi32> {
    tt.return %x : tensor<8xi32>
  }

  tt.func private @sink_div8(%x: tensor<8xi32> {tt.divisibility = 8 : i32}) -> tensor<8xi32> {
    tt.return %x : tensor<8xi32>
  }

  tt.func public @src(%cond: tensor<8xi1>) -> tensor<8xi32> {
    %c0 = arith.constant dense<0> : tensor<8xi32>
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %sel = arith.select %cond, %r, %c0 : tensor<8xi1>, tensor<8xi32>
    %res = tt.call @sink_div1(%sel) : (tensor<8xi32>) -> tensor<8xi32>
    tt.return %res : tensor<8xi32>
  }

  tt.func public @tgt(%cond: tensor<8xi1>) -> tensor<8xi32> {
    %c0 = arith.constant dense<0> : tensor<8xi32>
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %sel = arith.select %cond, %r, %c0 : tensor<8xi1>, tensor<8xi32>
    %res = tt.call @sink_div8(%sel) : (tensor<8xi32>) -> tensor<8xi32>
    tt.return %res : tensor<8xi32>
  }
}
