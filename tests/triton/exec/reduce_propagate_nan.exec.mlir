// Upstream Triton executable tests: python/test/unit/language/test_standard.py
// (test_max_propagate_nan, test_min_propagate_nan, test_reduce_return_indices_propagate_nan_tie_break_left).
// Exact 4x4 matrix with NaNs:
//   [[1.0, nan, 9.0, 0.0],
//    [nan, -1.0, nan, 4.0],
//    [3.0, nan, 5.0, nan],
//    [2.0, 7.0, nan, 6.0]]
// PropagateNan.NONE max -> [3.0, 7.0, 9.0, 6.0], PropagateNan.ALL -> [nan, nan, nan, nan],
// tie-break-left NaN indices -> [1, 0, 1, 2].
// TEST-ARGS: --cex-full --arg=0="[1.0,0x7fc00000,9.0,0.0,0x7fc00000,-1.0,0x7fc00000,4.0,3.0,0x7fc00000,5.0,0x7fc00000,2.0,7.0,0x7fc00000,6.0]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b0 #x80 #b10000000000000000000000), (fp #b0 #x81 #b11000000000000000000000), (fp #b0 #x82 #b00100000000000000000000), (fp #b0 #x81 #b10000000000000000000000)]
// CHECK: ret_1 = [(_ NaN 8 24), (_ NaN 8 24), (_ NaN 8 24), (_ NaN 8 24)]
// CHECK: ret_2 = [#x00000001, #x00000000, #x00000001, #x00000002]
module {
  tt.func public @reduce_nan_modes(%a: tensor<4x4xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xi32>) {
    %max_none = "tt.reduce"(%a) <{axis = 0 : i32}> ({
    ^bb0(%x: f32, %y: f32):
      %m = arith.maxnumf %x, %y : f32
      tt.reduce.return %m : f32
    }) : (tensor<4x4xf32>) -> tensor<4xf32>

    %max_all = "tt.reduce"(%a) <{axis = 0 : i32}> ({
    ^bb0(%x: f32, %y: f32):
      %m = arith.maximumf %x, %y : f32
      tt.reduce.return %m : f32
    }) : (tensor<4x4xf32>) -> tensor<4xf32>

    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %idx = tt.broadcast %re : tensor<4x1xi32> -> tensor<4x4xi32>
    %res:2 = "tt.reduce"(%a, %idx) <{axis = 0 : i32}> ({
    ^bb0(%av: f32, %ai: i32, %bv: f32, %bi: i32):
      %a_nan = arith.cmpf une, %av, %av : f32
      %b_nan = arith.cmpf une, %bv, %bv : f32
      %a_gt = arith.cmpf ogt, %av, %bv : f32
      %eq = arith.cmpf oeq, %av, %bv : f32
      %both_nan = arith.andi %a_nan, %b_nan : i1
      %tie = arith.ori %eq, %both_nan : i1
      %i_lt = arith.cmpi slt, %ai, %bi : i32
      %tie_win = arith.andi %tie, %i_lt : i1
      %not_b_nan = arith.xori %b_nan, %b_nan : i1
      %c1 = arith.constant true
      %nb = arith.xori %b_nan, %c1 : i1
      %a_only_nan = arith.andi %a_nan, %nb : i1
      %p1 = arith.ori %a_only_nan, %a_gt : i1
      %take_a = arith.ori %p1, %tie_win : i1
      %ov = arith.select %take_a, %av, %bv : f32
      %oi = arith.select %take_a, %ai, %bi : i32
      tt.reduce.return %ov, %oi : f32, i32
    }) : (tensor<4x4xf32>, tensor<4x4xi32>) -> (tensor<4xf32>, tensor<4xi32>)
    tt.return %max_none, %max_all, %res#1 : tensor<4xf32>, tensor<4xf32>, tensor<4xi32>
  }
}
