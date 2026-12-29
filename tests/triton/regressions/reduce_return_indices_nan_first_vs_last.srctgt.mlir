// Upstream Triton regression: python/test/unit/language/test_standard.py (test_reduce_return_indices_propagate_nan)
// Under PropagateNan.ALL with tie_break_left=True, returning a finite element's index when a NaN is present is wrong.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<4xf32>) -> i32 {
    %idx = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %v, %i = "tt.reduce"(%x, %idx) <{axis = 0 : i32}> ({
    ^bb0(%av: f32, %ai: i32, %bv: f32, %bi: i32):
      %anan = arith.cmpf uno, %av, %av : f32
      %bnan = arith.cmpf uno, %bv, %bv : f32
      %gt = arith.cmpf ogt, %av, %bv : f32
      %eq = arith.cmpf oeq, %av, %bv : f32
      %both_nan = arith.andi %anan, %bnan : i1
      %tie_cond = arith.ori %eq, %both_nan : i1
      %lti = arith.cmpi slt, %ai, %bi : i32
      %tie = arith.andi %tie_cond, %lti : i1
      %only_a_nan = arith.andi %anan, %bnan : i1
      %not_bnan = arith.xori %bnan, %only_a_nan : i1
      %a_wins_nan = arith.andi %anan, %not_bnan : i1
      %p0 = arith.ori %gt, %tie : i1
      %pick = arith.ori %p0, %a_wins_nan : i1
      %rv = arith.select %pick, %av, %bv : f32
      %ri = arith.select %pick, %ai, %bi : i32
      tt.reduce.return %rv, %ri : f32, i32
    }) : (tensor<4xf32>, tensor<4xi32>) -> (f32, i32)
    tt.return %i : i32
  }

  tt.func public @tgt(%x: tensor<4xf32>) -> i32 {
    %idx = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %v, %i = "tt.reduce"(%x, %idx) <{axis = 0 : i32}> ({
    ^bb0(%av: f32, %ai: i32, %bv: f32, %bi: i32):
      %gt = arith.cmpf ogt, %av, %bv : f32
      %eq = arith.cmpf oeq, %av, %bv : f32
      %lti = arith.cmpi slt, %ai, %bi : i32
      %tie = arith.andi %eq, %lti : i1
      %pick = arith.ori %gt, %tie : i1
      %rv = arith.select %pick, %av, %bv : f32
      %ri = arith.select %pick, %ai, %bi : i32
      tt.reduce.return %rv, %ri : f32, i32
    }) : (tensor<4xf32>, tensor<4xi32>) -> (f32, i32)
    tt.return %i : i32
  }
}
