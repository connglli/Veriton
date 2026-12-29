// Upstream Triton regression: python/test/unit/language/test_core.py (test_cast_bf16_rounding)
// 3-way check on f64 -> bf16 single vs f64 -> f32 -> bf16 double rounding at 1 + 2^-8 + 2^-40.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f64:0x3ff00fffffc00000,0x3ff0100000000000,0x3ff0100000400000,0x3ff0300000000000 --arg=1=buf:bf16:4 %s | grep -q "ORACLE_MATCH"
// RUN: not %triton-exec --diff %s %S/bf16_f64_double_round.tgt.mlir --arg=0=buf:f64:0x3ff00fffffc00000,0x3ff0100000000000,0x3ff0100000400000,0x3ff0300000000000 --arg=1=buf:bf16:4 | grep -q "GPU_DIFF"
// RUN: not %veriton-tv --concrete-precheck %s %S/bf16_f64_double_round.tgt.mlir | grep -q "Mismatch in global memory"
module {
  tt.func public @k_f64_bf16(%in_ptr: !tt.ptr<f64>, %out_ptr: !tt.ptr<bf16>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ib = tt.splat %in_ptr : !tt.ptr<f64> -> tensor<4x!tt.ptr<f64>>
    %ip = tt.addptr %ib, %off : tensor<4x!tt.ptr<f64>>, tensor<4xi32>
    %x = tt.load %ip : tensor<4x!tt.ptr<f64>>
    %r = arith.truncf %x : tensor<4xf64> to tensor<4xbf16>
    %ob = tt.splat %out_ptr : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %op = tt.addptr %ob, %off : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    tt.store %op, %r : tensor<4x!tt.ptr<bf16>>
    tt.return
  }
}
