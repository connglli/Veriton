// Upstream Triton executable tests: python/test/unit/language/test_core.py
// (test_histogram_silent_data_corruption & test_histogram_compare_mask).
// Live GPU vs veriton-eval bit-exact cross-check ensuring masked histogram stores do not corrupt untouched lanes.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:0,2,2,0 --arg=1=buf:i32:9,9,9,9 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_hist_compare_mask(%x_ptr: !tt.ptr<i32>, %out_ptr: !tt.ptr<i32>) {
    %c0 = arith.constant dense<0> : tensor<4xi32>
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %xb = tt.splat %x_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %xp = tt.addptr %xb, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %x = tt.load %xp : tensor<4x!tt.ptr<i32>>
    %h = tt.histogram %x : tensor<4xi32> -> tensor<4xi32>
    %mask = arith.cmpi sgt, %h, %c0 : tensor<4xi32>
    %ob = tt.splat %out_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %op = tt.addptr %ob, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %op, %h, %mask : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
