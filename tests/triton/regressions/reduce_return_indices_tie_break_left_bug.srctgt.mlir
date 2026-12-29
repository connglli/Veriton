// Upstream Triton regression: python/test/unit/language/test_standard.py (test_reduce_return_indices_propagate_nan_tie_break_left)
// Using <= instead of < for tie-breaking picks the rightmost index instead of the leftmost index.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<4xi32>) -> i32 {
    %idx = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %v, %i = "tt.reduce"(%x, %idx) <{axis = 0 : i32}> ({
    ^bb0(%av: i32, %ai: i32, %bv: i32, %bi: i32):
      %gt = arith.cmpi sgt, %av, %bv : i32
      %eq = arith.cmpi eq, %av, %bv : i32
      %lti = arith.cmpi slt, %ai, %bi : i32
      %tie = arith.andi %eq, %lti : i1
      %pick = arith.ori %gt, %tie : i1
      %rv = arith.select %pick, %av, %bv : i32
      %ri = arith.select %pick, %ai, %bi : i32
      tt.reduce.return %rv, %ri : i32, i32
    }) : (tensor<4xi32>, tensor<4xi32>) -> (i32, i32)
    tt.return %i : i32
  }

  tt.func public @tgt(%x: tensor<4xi32>) -> i32 {
    %idx = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %v, %i = "tt.reduce"(%x, %idx) <{axis = 0 : i32}> ({
    ^bb0(%av: i32, %ai: i32, %bv: i32, %bi: i32):
      %gt = arith.cmpi sgt, %av, %bv : i32
      %eq = arith.cmpi eq, %av, %bv : i32
      %gti = arith.cmpi sgt, %ai, %bi : i32
      %tie = arith.andi %eq, %gti : i1
      %pick = arith.ori %gt, %tie : i1
      %rv = arith.select %pick, %av, %bv : i32
      %ri = arith.select %pick, %ai, %bi : i32
      tt.reduce.return %rv, %ri : i32, i32
    }) : (tensor<4xi32>, tensor<4xi32>) -> (i32, i32)
    tt.return %i : i32
  }
}
