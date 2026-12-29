// Upstream Triton regression: python/test/unit/language/test_core.py (test_umulhi)
// 3-way check: GPU vs veriton-eval, GPU --diff vs signed high-half multiply, and veriton-tv.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:0,1,0x80000000,0xffffffff --arg=1=buf:i32:0xffffffff,0xffffffff,0x80000000,0xffffffff --arg=2=buf:i32:4 %s | grep -q "ORACLE_MATCH"
// RUN: not %triton-exec --diff %s %S/umulhi_vs_smulhi.tgt.mlir --arg=0=buf:i32:0,1,0x80000000,0xffffffff --arg=1=buf:i32:0xffffffff,0xffffffff,0x80000000,0xffffffff --arg=2=buf:i32:4 | grep -q "GPU_DIFF"
// RUN: not %veriton-tv %s %S/umulhi_vs_smulhi.tgt.mlir | grep -q "Mismatch in global memory"
module {
  tt.func public @k_umulhi(%A: !tt.ptr<i32>, %B: !tt.ptr<i32>, %O: !tt.ptr<i32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ab = tt.splat %A : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ap = tt.addptr %ab, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %a = tt.load %ap : tensor<4x!tt.ptr<i32>>
    %bb = tt.splat %B : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %bp = tt.addptr %bb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %b = tt.load %bp : tensor<4x!tt.ptr<i32>>
    %r = tt.mulhiui %a, %b : tensor<4xi32>
    %ob = tt.splat %O : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %op = tt.addptr %ob, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %op, %r : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
