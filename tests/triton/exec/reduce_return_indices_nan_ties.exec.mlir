// Upstream Triton executable test: python/test/unit/language/test_standard.py
// (test_reduce_return_indices_propagate_nan_tie_break_left: exact 4x4 matrix -> [1, 0, 1, 2]).
// TEST-ARGS: --cex-full --arg=0="[1.0, nan, 9.0, 0.0, nan, -1.0, nan, 4.0, 3.0, nan, 5.0, nan, 2.0, 7.0, nan, 6.0]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#x00000001, #x00000000, #x00000001, #x00000002]
module {
  tt.func public @argmax_nan_tie_left(%a: tensor<4x4xf32>) -> tensor<4xi32> {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %idx = tt.broadcast %re : tensor<4x1xi32> -> tensor<4x4xi32>
    %v, %i = "tt.reduce"(%a, %idx) <{axis = 0 : i32}> ({
    ^bb0(%av: f32, %ai: i32, %bv: f32, %bi: i32):
      %true = arith.constant true
      %anan = arith.cmpf uno, %av, %av : f32
      %bnan = arith.cmpf uno, %bv, %bv : f32
      %nbnan = arith.xori %bnan, %true : i1
      %gt = arith.cmpf ogt, %av, %bv : f32
      %eq = arith.cmpf oeq, %av, %bv : f32
      %both_nan = arith.andi %anan, %bnan : i1
      %tie_val = arith.ori %eq, %both_nan : i1
      %lti = arith.cmpi slt, %ai, %bi : i32
      %tie = arith.andi %tie_val, %lti : i1
      %only_a = arith.andi %anan, %nbnan : i1
      %p0 = arith.ori %gt, %tie : i1
      %pick = arith.ori %p0, %only_a : i1
      %rv = arith.select %pick, %av, %bv : f32
      %ri = arith.select %pick, %ai, %bi : i32
      tt.reduce.return %rv, %ri : f32, i32
    }) : (tensor<4x4xf32>, tensor<4x4xi32>) -> (tensor<4xf32>, tensor<4xi32>)
    tt.return %i : tensor<4xi32>
  }
}
