// Upstream Triton regression: python/test/regression/test_functional_regressions.py (test_reverse_range)
// Live GPU vs veriton-eval bit-exact cross-check on negative-stride load in_ptr + (8 - arange(0, 8)).
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:0.0,1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0,10.0,11.0 --arg=1=buf:f32:8 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_reverse_range(%in_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>) {
    %c8 = arith.constant dense<8> : tensor<8xi32>
    %x0 = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %off = arith.subi %c8, %x0 : tensor<8xi32>
    %ib = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %ip = tt.addptr %ib, %off : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %v = tt.load %ip : tensor<8x!tt.ptr<f32>>
    %ob = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %op = tt.addptr %ob, %x0 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    tt.store %op, %v : tensor<8x!tt.ptr<f32>>
    tt.return
  }
}
