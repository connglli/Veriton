// Upstream Triton regression: python/test/unit/language/test_core.py (linear_recurrence scan)
// 3-way check: GPU vs veriton-eval, GPU --diff vs swapped combine args, and veriton-tv.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:2,3,4,5 --arg=1=buf:i32:1,5,2,7 --arg=2=buf:i32:4 --arg=3=buf:i32:4 %s | grep -q "ORACLE_MATCH"
// RUN: not %triton-exec --diff %s %S/scan_linear_recurrence.tgt.mlir --arg=0=buf:i32:2,3,4,5 --arg=1=buf:i32:1,5,2,7 --arg=2=buf:i32:4 --arg=3=buf:i32:4 | grep -q "GPU_DIFF"
// RUN: not %veriton-tv %s %S/scan_linear_recurrence.tgt.mlir | grep -q "Mismatch in global memory"
module {
  tt.func public @k_lin_rec(%A: !tt.ptr<i32>, %B: !tt.ptr<i32>, %OA: !tt.ptr<i32>, %OB: !tt.ptr<i32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ab = tt.splat %A : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ap = tt.addptr %ab, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %a = tt.load %ap : tensor<4x!tt.ptr<i32>>
    %bb = tt.splat %B : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %bp = tt.addptr %bb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %b = tt.load %bp : tensor<4x!tt.ptr<i32>>
    %ra, %rb = "tt.scan"(%a, %b) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a1: i32, %b1: i32, %a2: i32, %b2: i32):
      %na = arith.muli %a2, %a1 : i32
      %p = arith.muli %a2, %b1 : i32
      %nb = arith.addi %p, %b2 : i32
      tt.scan.return %na, %nb : i32, i32
    }) : (tensor<4xi32>, tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>)
    %oab = tt.splat %OA : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %oap = tt.addptr %oab, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %oap, %ra : tensor<4x!tt.ptr<i32>>
    %obb = tt.splat %OB : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %obp = tt.addptr %obb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %obp, %rb : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
