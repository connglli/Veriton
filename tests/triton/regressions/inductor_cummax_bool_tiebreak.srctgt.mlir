// Upstream Triton regression: python/test/regression/test_functional_regressions.py (test_inductor_cummax_bool)
// Multi-operand associative_scan for cummax on (i1, i64) must break equal-value ties
// in favor of the larger index; dropping the tie-break clause returns wrong indices.
// ERROR: Value mismatch
module {
  tt.func public @src(%vals: tensor<4xi1>) -> (tensor<4xi1>, tensor<4xi64>) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %idx = arith.extsi %r : tensor<4xi32> to tensor<4xi64>
    %res:2 = "tt.scan"(%vals, %idx) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a0: i1, %a1: i64, %b0: i1, %b1: i64):
      %gt = arith.cmpi ugt, %a0, %b0 : i1
      %eq = arith.cmpi eq, %a0, %b0 : i1
      %igt = arith.cmpi sgt, %a1, %b1 : i64
      %tie = arith.andi %eq, %igt : i1
      %take_a = arith.ori %gt, %tie : i1
      %ov = arith.select %take_a, %a0, %b0 : i1
      %oi = arith.select %take_a, %a1, %b1 : i64
      tt.scan.return %ov, %oi : i1, i64
    }) : (tensor<4xi1>, tensor<4xi64>) -> (tensor<4xi1>, tensor<4xi64>)
    tt.return %res#0, %res#1 : tensor<4xi1>, tensor<4xi64>
  }

  tt.func public @tgt(%vals: tensor<4xi1>) -> (tensor<4xi1>, tensor<4xi64>) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %idx = arith.extsi %r : tensor<4xi32> to tensor<4xi64>
    %res:2 = "tt.scan"(%vals, %idx) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a0: i1, %a1: i64, %b0: i1, %b1: i64):
      %take_a = arith.cmpi uge, %a0, %b0 : i1
      %ov = arith.select %take_a, %a0, %b0 : i1
      %oi = arith.select %take_a, %a1, %b1 : i64
      tt.scan.return %ov, %oi : i1, i64
    }) : (tensor<4xi1>, tensor<4xi64>) -> (tensor<4xi1>, tensor<4xi64>)
    tt.return %res#0, %res#1 : tensor<4xi1>, tensor<4xi64>
  }
}
