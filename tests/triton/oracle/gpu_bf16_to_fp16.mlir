// Upstream Triton executable test: python/test/unit/runtime/test_interpreter.py
// (test_bf16_to_fp16_rounding_and_overflow).
// Live GPU vs veriton-eval bit-exact cross-check across all 12 edge-case bit patterns.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:bf16:0x0000,0x8000,0x3f80,0xbf80,0x4781,0xc781,0x3300,0x3301,0x33c0,0xb3c0,0x7f80,0xff80,0x3f81,0x3f82,0x7fc0,0x0001 --arg=1=buf:f16:16 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_bf16_to_fp16(%src: !tt.ptr<bf16>, %dst: !tt.ptr<f16>) {
    %off = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %sb = tt.splat %src : !tt.ptr<bf16> -> tensor<16x!tt.ptr<bf16>>
    %sp = tt.addptr %sb, %off : tensor<16x!tt.ptr<bf16>>, tensor<16xi32>
    %x = tt.load %sp : tensor<16x!tt.ptr<bf16>>
    %y = tt.fp_to_fp %x, rounding = rtne : tensor<16xbf16> -> tensor<16xf16>
    %db = tt.splat %dst : !tt.ptr<f16> -> tensor<16x!tt.ptr<f16>>
    %dp = tt.addptr %db, %off : tensor<16x!tt.ptr<f16>>, tensor<16xi32>
    tt.store %dp, %y : tensor<16x!tt.ptr<f16>>
    tt.return
  }
}
