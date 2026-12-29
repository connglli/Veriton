// Upstream Triton executable test: python/test/unit/language/test_core.py (test_call)
// Live GPU vs veriton-eval bit-exact cross-check on intra-module tt.call helper chain.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:1,2,3,4 --arg=1=buf:i32:10,20,30,40 --arg=2=buf:i32:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func private @add_one(%x: tensor<4xi32>) -> tensor<4xi32> {
    %c1 = arith.constant dense<1> : tensor<4xi32>
    %r = arith.addi %x, %c1 : tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func public @k_call(%A: !tt.ptr<i32>, %B: !tt.ptr<i32>, %O: !tt.ptr<i32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ab = tt.splat %A : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ap = tt.addptr %ab, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %a = tt.load %ap : tensor<4x!tt.ptr<i32>>
    %bb = tt.splat %B : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %bp = tt.addptr %bb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %b = tt.load %bp : tensor<4x!tt.ptr<i32>>
    %a1 = tt.call @add_one(%a) : (tensor<4xi32>) -> tensor<4xi32>
    %p = arith.muli %a1, %b : tensor<4xi32>
    %ob = tt.splat %O : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %op = tt.addptr %ob, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %op, %p : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
