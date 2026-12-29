// Upstream Triton regression: python/test/unit/language/test_core.py (test_floordiv)
// 3-way check on [7, -7, 7, -7] / [3, 3, -3, -3]: GPU vs veriton-eval, GPU --diff vs floordivsi, and veriton-tv.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:7,-7,7,-7 --arg=1=buf:i32:3,3,-3,-3 --arg=2=buf:i32:4 %s | grep -q "ORACLE_MATCH"
// RUN: not %triton-exec --diff %s %S/floordiv_vs_divsi.tgt.mlir --arg=0=buf:i32:7,-7,7,-7 --arg=1=buf:i32:3,3,-3,-3 --arg=2=buf:i32:4 | grep -q "GPU_DIFF"
// RUN: not %veriton-tv %s %S/floordiv_vs_divsi.tgt.mlir | grep -q "Mismatch in global memory"
module {
  tt.func public @k_floordiv(%X: !tt.ptr<i32>, %Y: !tt.ptr<i32>, %Z: !tt.ptr<i32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %xb = tt.splat %X : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %xp = tt.addptr %xb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %x = tt.load %xp : tensor<4x!tt.ptr<i32>>
    %yb = tt.splat %Y : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %yp = tt.addptr %yb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %y = tt.load %yp : tensor<4x!tt.ptr<i32>>
    %q = arith.divsi %x, %y : tensor<4xi32>
    %zb = tt.splat %Z : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %zp = tt.addptr %zb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %zp, %q : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
