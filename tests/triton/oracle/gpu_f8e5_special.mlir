// Upstream Triton executable test: python/test/unit/runtime/test_interpreter.py
// (test_fp8_upcast_special_codes, f8E5M2 -> f32).
// Live GPU vs veriton-eval bit-exact cross-check on +inf (0x7c), -inf (0xfc), NaN (0x7d), 1.0 (0x3c).
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f8E5M2:0x7c,0xfc,0x7d,0x3c --arg=1=buf:f32:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_f8e5_to_f32(%src: !tt.ptr<f8E5M2>, %dst: !tt.ptr<f32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %sb = tt.splat %src : !tt.ptr<f8E5M2> -> tensor<4x!tt.ptr<f8E5M2>>
    %sp = tt.addptr %sb, %off : tensor<4x!tt.ptr<f8E5M2>>, tensor<4xi32>
    %x = tt.load %sp : tensor<4x!tt.ptr<f8E5M2>>
    %y = tt.fp_to_fp %x : tensor<4xf8E5M2> -> tensor<4xf32>
    %db = tt.splat %dst : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %dp = tt.addptr %db, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %dp, %y : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
