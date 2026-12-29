// Upstream Triton regression: python/test/unit/language/test_core.py (test_histogram_out_of_range)
// 3-way check on [0, 1, 2, 3, 4, 4, 5, -1]: GPU vs veriton-eval, GPU --diff vs clamped histogram, and veriton-tv.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:0,1,2,3,4,4,5,-1 --arg=1=buf:i32:4 %s | grep -q "ORACLE_MATCH"
// RUN: not %triton-exec --diff %s %S/histogram_oob_clamp.tgt.mlir --arg=0=buf:i32:0,1,2,3,4,4,5,-1 --arg=1=buf:i32:4 | grep -q "GPU_DIFF"
// RUN: not %veriton-tv %s %S/histogram_oob_clamp.tgt.mlir | grep -q "Mismatch in global memory"
module {
  tt.func public @k_histogram_oor(%x_ptr: !tt.ptr<i32>, %z_ptr: !tt.ptr<i32>) {
    %off8 = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %off4 = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %xb = tt.splat %x_ptr : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %xp = tt.addptr %xb, %off8 : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %x = tt.load %xp : tensor<8x!tt.ptr<i32>>
    %h = tt.histogram %x : tensor<8xi32> -> tensor<4xi32>
    %zb = tt.splat %z_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %zp = tt.addptr %zb, %off4 : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %zp, %h : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
