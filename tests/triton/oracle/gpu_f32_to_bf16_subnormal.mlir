// Upstream Triton executable test: python/test/unit/runtime/test_interpreter.py
// (test_float_conversion_subnormal_rounding, f32 -> bf16).
// Live GPU vs veriton-eval bit-exact cross-check on subnormal tie-to-even f32->bf16 patterns.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:0x00008000,0x00018000,0x007f8000,0x80008000 --arg=1=buf:bf16:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_f32_to_bf16(%src: !tt.ptr<f32>, %dst: !tt.ptr<bf16>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %sb = tt.splat %src : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %sp = tt.addptr %sb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x = tt.load %sp : tensor<4x!tt.ptr<f32>>
    %y = tt.fp_to_fp %x, rounding = rtne : tensor<4xf32> -> tensor<4xbf16>
    %db = tt.splat %dst : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %dp = tt.addptr %db, %off : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    tt.store %dp, %y : tensor<4x!tt.ptr<bf16>>
    tt.return
  }
}
