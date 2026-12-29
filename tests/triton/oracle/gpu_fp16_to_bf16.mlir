// Upstream Triton executable test: python/test/unit/runtime/test_interpreter.py
// (test_fp16_to_bf16_exact_values).
// Live GPU vs veriton-eval bit-exact cross-check across all exact/subnormal/NaN f16 bit patterns.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f16:0x0000,0x8000,0x3c00,0xbc00,0x3c08,0x0001,0x7c00,0xfc00,0x7e00,0x8001,0x3c01,0x3c02,0x7bff,0xfbff,0x0400,0x8400 --arg=1=buf:bf16:16 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_fp16_to_bf16(%src: !tt.ptr<f16>, %dst: !tt.ptr<bf16>) {
    %off = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %sb = tt.splat %src : !tt.ptr<f16> -> tensor<16x!tt.ptr<f16>>
    %sp = tt.addptr %sb, %off : tensor<16x!tt.ptr<f16>>, tensor<16xi32>
    %x = tt.load %sp : tensor<16x!tt.ptr<f16>>
    %y = tt.fp_to_fp %x, rounding = rtne : tensor<16xf16> -> tensor<16xbf16>
    %db = tt.splat %dst : !tt.ptr<bf16> -> tensor<16x!tt.ptr<bf16>>
    %dp = tt.addptr %db, %off : tensor<16x!tt.ptr<bf16>>, tensor<16xi32>
    tt.store %dp, %y : tensor<16x!tt.ptr<bf16>>
    tt.return
  }
}
