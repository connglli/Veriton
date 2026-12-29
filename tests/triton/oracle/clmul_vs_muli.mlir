// Upstream Triton regression: python/test/unit/language/test_core.py (test_clmul)
// 3-way check: GPU vs veriton-eval, GPU --diff vs muli bug, and veriton-tv.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:3,7,0x55555555,0xffffffff --arg=1=buf:i32:3,5,0x33333333,0x80000001 --arg=2=buf:i32:4 %s | grep -q "ORACLE_MATCH"
// RUN: not %triton-exec --diff %s %S/clmul_vs_muli.tgt.mlir --arg=0=buf:i32:3,7,0x55555555,0xffffffff --arg=1=buf:i32:3,5,0x33333333,0x80000001 --arg=2=buf:i32:4 | grep -q "GPU_DIFF"
// RUN: not %veriton-tv %s %S/clmul_vs_muli.tgt.mlir | grep -q "Mismatch in global memory"
module {
  tt.func public @k_clmul(%A: !tt.ptr<i32>, %B: !tt.ptr<i32>, %O: !tt.ptr<i32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ab = tt.splat %A : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ap = tt.addptr %ab, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %a = tt.load %ap : tensor<4x!tt.ptr<i32>>
    %bb = tt.splat %B : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %bp = tt.addptr %bb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %b = tt.load %bp : tensor<4x!tt.ptr<i32>>
    %r = tt.clmul %a, %b : tensor<4xi32>
    %ob = tt.splat %O : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %op = tt.addptr %ob, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %op, %r : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
