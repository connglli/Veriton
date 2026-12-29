// Upstream Triton executable test: python/test/unit/language/test_core.py (test_umulhi i64)
// Live GPU vs veriton-eval bit-exact cross-check on 64-bit tt.mulhiui boundary values.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i64:0,1,0x8000000000000000,-1 --arg=1=buf:i64:-1,-1,2,-1 --arg=2=buf:i64:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_umulhi_i64(%A: !tt.ptr<i64>, %B: !tt.ptr<i64>, %O: !tt.ptr<i64>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ab = tt.splat %A : !tt.ptr<i64> -> tensor<4x!tt.ptr<i64>>
    %ap = tt.addptr %ab, %off : tensor<4x!tt.ptr<i64>>, tensor<4xi32>
    %a = tt.load %ap : tensor<4x!tt.ptr<i64>>
    %bb = tt.splat %B : !tt.ptr<i64> -> tensor<4x!tt.ptr<i64>>
    %bp = tt.addptr %bb, %off : tensor<4x!tt.ptr<i64>>, tensor<4xi32>
    %b = tt.load %bp : tensor<4x!tt.ptr<i64>>
    %r = tt.mulhiui %a, %b : tensor<4xi64>
    %ob = tt.splat %O : !tt.ptr<i64> -> tensor<4x!tt.ptr<i64>>
    %op = tt.addptr %ob, %off : tensor<4x!tt.ptr<i64>>, tensor<4xi32>
    tt.store %op, %r : tensor<4x!tt.ptr<i64>>
    tt.return
  }
}
