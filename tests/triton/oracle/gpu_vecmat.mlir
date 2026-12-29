// Upstream Triton regression: python/test/regression/test_functional_regressions.py (test_vecmat)
// Live GPU vs veriton-eval bit-exact cross-check on 3D broadcast + mul + sum + transpose.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:1,2,3,4,5,6,7,8 --arg=1=buf:f32:1,0,2,1,0,1,1,2,2,1,0,1,1,2,1,0 --arg=2=buf:f32:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_vecmat(%A: !tt.ptr<f32>, %B: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %c4 = arith.constant dense<4> : tensor<2x1xi32>
    %c8_3d = arith.constant dense<8> : tensor<1x2x1xi32>
    %c4_3d = arith.constant dense<4> : tensor<2x1x1xi32>
    %c2 = arith.constant dense<2> : tensor<2x1xi32>
    %r2 = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %r4 = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %a0 = tt.expand_dims %r2 {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %a1 = arith.muli %a0, %c4 : tensor<2x1xi32>
    %a2 = tt.expand_dims %r4 {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %a3 = tt.broadcast %a1 : tensor<2x1xi32> -> tensor<2x4xi32>
    %a4 = tt.broadcast %a2 : tensor<1x4xi32> -> tensor<2x4xi32>
    %a_off = arith.addi %a3, %a4 : tensor<2x4xi32>
    %abp = tt.splat %A : !tt.ptr<f32> -> tensor<2x4x!tt.ptr<f32>>
    %ap = tt.addptr %abp, %a_off : tensor<2x4x!tt.ptr<f32>>, tensor<2x4xi32>
    %a = tt.load %ap : tensor<2x4x!tt.ptr<f32>>
    %bm = tt.expand_dims %r2 {axis = 0 : i32} : tensor<2xi32> -> tensor<1x2xi32>
    %bm3 = tt.expand_dims %bm {axis = 2 : i32} : tensor<1x2xi32> -> tensor<1x2x1xi32>
    %bms = arith.muli %bm3, %c8_3d : tensor<1x2x1xi32>
    %bn = tt.expand_dims %r2 {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %bn3 = tt.expand_dims %bn {axis = 2 : i32} : tensor<2x1xi32> -> tensor<2x1x1xi32>
    %bns = arith.muli %bn3, %c4_3d : tensor<2x1x1xi32>
    %b0 = tt.broadcast %bms : tensor<1x2x1xi32> -> tensor<2x2x1xi32>
    %b1 = tt.broadcast %bns : tensor<2x1x1xi32> -> tensor<2x2x1xi32>
    %b2 = arith.addi %b0, %b1 : tensor<2x2x1xi32>
    %bk = tt.expand_dims %r4 {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %bk3 = tt.expand_dims %bk {axis = 0 : i32} : tensor<1x4xi32> -> tensor<1x1x4xi32>
    %b3 = tt.broadcast %b2 : tensor<2x2x1xi32> -> tensor<2x2x4xi32>
    %b4 = tt.broadcast %bk3 : tensor<1x1x4xi32> -> tensor<2x2x4xi32>
    %b_off = arith.addi %b3, %b4 : tensor<2x2x4xi32>
    %bbp = tt.splat %B : !tt.ptr<f32> -> tensor<2x2x4x!tt.ptr<f32>>
    %bp = tt.addptr %bbp, %b_off : tensor<2x2x4x!tt.ptr<f32>>, tensor<2x2x4xi32>
    %b = tt.load %bp : tensor<2x2x4x!tt.ptr<f32>>
    %ae = tt.expand_dims %a {axis = 0 : i32} : tensor<2x4xf32> -> tensor<1x2x4xf32>
    %aeb = tt.broadcast %ae : tensor<1x2x4xf32> -> tensor<2x2x4xf32>
    %prod = arith.mulf %aeb, %b : tensor<2x2x4xf32>
    %sum = "tt.reduce"(%prod) <{axis = 2 : i32}> ({
    ^bb0(%x: f32, %y: f32):
      %s = arith.addf %x, %y : f32
      tt.reduce.return %s : f32
    }) : (tensor<2x2x4xf32>) -> tensor<2x2xf32>
    %tr = tt.trans %sum {order = array<i32: 1, 0>} : tensor<2x2xf32> -> tensor<2x2xf32>
    %o0 = arith.muli %a0, %c2 : tensor<2x1xi32>
    %o1 = tt.expand_dims %r2 {axis = 0 : i32} : tensor<2xi32> -> tensor<1x2xi32>
    %o2 = tt.broadcast %o0 : tensor<2x1xi32> -> tensor<2x2xi32>
    %o3 = tt.broadcast %o1 : tensor<1x2xi32> -> tensor<2x2xi32>
    %o_off = arith.addi %o2, %o3 : tensor<2x2xi32>
    %obp = tt.splat %out : !tt.ptr<f32> -> tensor<2x2x!tt.ptr<f32>>
    %op = tt.addptr %obp, %o_off : tensor<2x2x!tt.ptr<f32>>, tensor<2x2xi32>
    tt.store %op, %tr : tensor<2x2x!tt.ptr<f32>>
    tt.return
  }
}
