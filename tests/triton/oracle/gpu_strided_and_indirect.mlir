// Upstream Triton executable test: python/test/unit/language/test_core.py (test_strided_load, test_indirect_store)
// Live GPU vs veriton-eval bit-exact cross-check on strided load + indirect indexed scatter store.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:10,20,30,40,50,60,70,80 --arg=1=buf:i32:3,1,2,0 --arg=2=buf:i32:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_strided_ind(%S: !tt.ptr<i32>, %IDX: !tt.ptr<i32>, %O: !tt.ptr<i32>) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %c2 = arith.constant dense<2> : tensor<4xi32>
    %soffs = arith.muli %r, %c2 : tensor<4xi32>
    %sb = tt.splat %S : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %sp = tt.addptr %sb, %soffs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %v = tt.load %sp : tensor<4x!tt.ptr<i32>>
    %ib = tt.splat %IDX : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ip = tt.addptr %ib, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %doffs = tt.load %ip : tensor<4x!tt.ptr<i32>>
    %ob = tt.splat %O : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %op = tt.addptr %ob, %doffs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %op, %v : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
