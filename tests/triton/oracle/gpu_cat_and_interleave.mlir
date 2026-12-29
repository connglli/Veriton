// Upstream Triton executable test: python/test/unit/language/test_core.py (test_cat, test_interleave)
// Live GPU vs veriton-eval bit-exact cross-check on tl.cat (join+trans+reshape) and interleave.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:1,2,3,4 --arg=1=buf:i32:10,20,30,40 --arg=2=buf:i32:8 --arg=3=buf:i32:8 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_cat_il(%A: !tt.ptr<i32>, %B: !tt.ptr<i32>, %O0: !tt.ptr<i32>, %O1: !tt.ptr<i32>) {
    %o4 = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %o8 = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %ab = tt.splat %A : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ap = tt.addptr %ab, %o4 : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %a = tt.load %ap : tensor<4x!tt.ptr<i32>>
    %bb = tt.splat %B : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %bp = tt.addptr %bb, %o4 : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %b = tt.load %bp : tensor<4x!tt.ptr<i32>>
    %j = tt.join %a, %b : tensor<4xi32> -> tensor<4x2xi32>
    %jt = tt.trans %j {order = array<i32: 1, 0>} : tensor<4x2xi32> -> tensor<2x4xi32>
    %c = tt.reshape %jt : tensor<2x4xi32> -> tensor<8xi32>
    %il = tt.reshape %j : tensor<4x2xi32> -> tensor<8xi32>
    %o0b = tt.splat %O0 : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %o0p = tt.addptr %o0b, %o8 : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    tt.store %o0p, %c : tensor<8x!tt.ptr<i32>>
    %o1b = tt.splat %O1 : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %o1p = tt.addptr %o1b, %o8 : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    tt.store %o1p, %il : tensor<8x!tt.ptr<i32>>
    tt.return
  }
}
