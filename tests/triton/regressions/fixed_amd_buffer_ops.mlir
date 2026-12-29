// Upstream Triton valid pass suite: test/TritonGPU/amd/amd-convert-buffer-ops-i64-offset.mlir
// & amd-fold-true-cmpi.mlir.
// Verifies AMDGPU buffer-op conversion (bounded i64 + negative-kept + shared addptr #9907)
// and range-based true-cmpi folding.
// RUN: %veriton-tv --passes=tritonamdgpu-convert-buffer-ops{gfx-arch=gfx942} %s > %t.1
// RUN: grep -q "0 incorrect transformations" %t.1 && grep -q "0 failed-to-prove transformations" %t.1 && grep -q "0 Veriton errors" %t.1
// RUN: %veriton-tv --passes=tritonamdgpu-fold-true-cmpi,canonicalize %s > %t.2
// RUN: grep -q "0 incorrect transformations" %t.2 && grep -q "0 failed-to-prove transformations" %t.2 && grep -q "0 Veriton errors" %t.2
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @load_i64_offset_bounded(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<4xf32, #blocked> {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32, #blocked>
    %re = arith.extsi %r : tensor<4xi32, #blocked> to tensor<4xi64, #blocked>
    %c16 = arith.constant 16 : i64
    %st = tt.splat %c16 : i64 -> tensor<4xi64, #blocked>
    %off = arith.muli %re, %st : tensor<4xi64, #blocked>
    %bp = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>, #blocked>
    %p = tt.addptr %bp, %off : tensor<4x!tt.ptr<f32>, #blocked>, tensor<4xi64, #blocked>
    %v = tt.load %p : tensor<4x!tt.ptr<f32>, #blocked>
    tt.return %v : tensor<4xf32, #blocked>
  }

  tt.func public @load_i64_offset_possibly_negative(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %off: i64) -> tensor<4xf32, #blocked> {
    %so = tt.splat %off : i64 -> tensor<4xi64, #blocked>
    %bp = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>, #blocked>
    %p = tt.addptr %bp, %so : tensor<4x!tt.ptr<f32>, #blocked>, tensor<4xi64, #blocked>
    %v = tt.load %p : tensor<4x!tt.ptr<f32>, #blocked>
    tt.return %v : tensor<4xf32, #blocked>
  }

  tt.func public @multi_load_shared_addptr_i64(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32}) -> tensor<4xi32, #blocked> {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32, #blocked>
    %re = arith.extsi %r : tensor<4xi32, #blocked> to tensor<4xi64, #blocked>
    %bp = tt.splat %arg0 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #blocked>
    %p = tt.addptr %bp, %re : tensor<4x!tt.ptr<i32>, #blocked>, tensor<4xi64, #blocked>
    %v1 = tt.load %p : tensor<4x!tt.ptr<i32>, #blocked>
    %v2 = tt.load %p : tensor<4x!tt.ptr<i32>, #blocked>
    %s = arith.addi %v1, %v2 : tensor<4xi32, #blocked>
    tt.return %s : tensor<4xi32, #blocked>
  }

  tt.func public @fold_tensor_cmpi() -> tensor<8xi1> {
    %t0 = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %t1 = tt.make_range {start = 16 : i32, end = 24 : i32} : tensor<8xi32>
    %cmp = arith.cmpi sgt, %t1, %t0 : tensor<8xi32>
    tt.return %cmp : tensor<8xi1>
  }
}
