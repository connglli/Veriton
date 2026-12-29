// Upstream Triton executable test: python/test/unit/language/test_standard.py (test_reduce_return_indices_propagate_nan_tie_break_left)
// Live GPU vs veriton-eval bit-exact cross-check on exact 4x4 NaN + tie-break-left argmax matrix.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:1.0,0x7fc00000,9.0,0.0,0x7fc00000,-1.0,0x7fc00000,4.0,3.0,0x7fc00000,5.0,0x7fc00000,2.0,7.0,0x7fc00000,6.0 --arg=1=buf:i32:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_argmax_nan_4x4(%X: !tt.ptr<f32>, %O: !tt.ptr<i32>) {
    %r16 = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %off = tt.reshape %r16 : tensor<16xi32> -> tensor<4x4xi32>
    %xb = tt.splat %X : !tt.ptr<f32> -> tensor<4x4x!tt.ptr<f32>>
    %xp = tt.addptr %xb, %off : tensor<4x4x!tt.ptr<f32>>, tensor<4x4xi32>
    %a = tt.load %xp : tensor<4x4x!tt.ptr<f32>>
    %r4 = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %re = tt.expand_dims %r4 {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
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
    %ob = tt.splat %O : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %op = tt.addptr %ob, %r4 : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %op, %i : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
