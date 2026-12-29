// Upstream Triton executable test: python/test/unit/language/test_core.py (test_sqrt_rn_special_values)
// Live GPU vs veriton-eval cross-check across all 16 special values (including signed zeros,
// subnormals, max, +/-inf, negative numbers, and PTX vs IEEE quiet-NaN equivalence).
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:0.0,-0.0,0x00000001,0x007fffff,0x00800000,0.25,1.0,2.0,4.0,0x7f7fffff,0x7f800000,0xff800000,-1.0,0x7fc00000,0x80000001,0x80800000 --arg=1=buf:f32:16 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_sqrt_rn(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>) {
    %off = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %xb = tt.splat %X : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %xp = tt.addptr %xb, %off : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %x = tt.load %xp : tensor<16x!tt.ptr<f32>>
    %y = tt.precise_sqrt %x : tensor<16xf32>
    %yb = tt.splat %Y : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %yp = tt.addptr %yb, %off : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %yp, %y : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}
