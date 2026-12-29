// Upstream Triton executable test: python/test/unit/language/test_core.py (masked load other & select)
// Live GPU vs veriton-eval bit-exact cross-check on masked load with other + vector select.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:10,20,30,40 --arg=1=buf:i32:4 --arg=2=i32:2 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_mask_other(%X: !tt.ptr<i32>, %O: !tt.ptr<i32>, %N: i32) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %nb = tt.splat %N : i32 -> tensor<4xi32>
    %m = arith.cmpi slt, %off, %nb : tensor<4xi32>
    %other = arith.constant dense<-7> : tensor<4xi32>
    %xb = tt.splat %X : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %xp = tt.addptr %xb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %v = tt.load %xp, %m, %other : tensor<4x!tt.ptr<i32>>
    %c1 = arith.constant dense<1> : tensor<4xi32>
    %v1 = arith.addi %v, %c1 : tensor<4xi32>
    %res = arith.select %m, %v1, %v : tensor<4xi1>, tensor<4xi32>
    %ob = tt.splat %O : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %op = tt.addptr %ob, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %op, %res : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
