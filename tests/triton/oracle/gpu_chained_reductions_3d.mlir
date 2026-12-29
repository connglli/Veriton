// Upstream Triton executable test: python/test/unit/language/test_core.py (test_chained_reductions)
// Live GPU vs veriton-eval bit-exact cross-check on 3D permute + chained reductions.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:1,2,3,4,5,6,7,8 --arg=1=buf:i32:2 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_chained_red(%I: !tt.ptr<i32>, %O: !tt.ptr<i32>) {
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %off = tt.reshape %r : tensor<8xi32> -> tensor<2x2x2xi32>
    %ib = tt.splat %I : !tt.ptr<i32> -> tensor<2x2x2x!tt.ptr<i32>>
    %ip = tt.addptr %ib, %off : tensor<2x2x2x!tt.ptr<i32>>, tensor<2x2x2xi32>
    %x = tt.load %ip : tensor<2x2x2x!tt.ptr<i32>>
    %p = tt.trans %x {order = array<i32: 2, 0, 1>} : tensor<2x2x2xi32> -> tensor<2x2x2xi32>
    %r0 = "tt.reduce"(%p) <{axis = 2 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.reduce.return %s : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %r1 = "tt.reduce"(%r0) <{axis = 1 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.reduce.return %s : i32
    }) : (tensor<2x2xi32>) -> tensor<2xi32>
    %ooff = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %ob = tt.splat %O : !tt.ptr<i32> -> tensor<2x!tt.ptr<i32>>
    %op = tt.addptr %ob, %ooff : tensor<2x!tt.ptr<i32>>, tensor<2xi32>
    tt.store %op, %r1 : tensor<2x!tt.ptr<i32>>
    tt.return
  }
}
