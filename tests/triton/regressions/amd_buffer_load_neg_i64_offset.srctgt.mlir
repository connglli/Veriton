// Upstream Triton regression: test/TritonGPU/amd/amd-convert-buffer-ops-i64-offset.mlir
// (@load_i64_offset_possibly_negative).
// Converting tt.load with a possibly-negative i64 offset into amdg.buffer_load via
// arith.trunci miscompiles negative offsets (which become OOB-to-0 in buffer_load).
// ERROR: Source is more defined than target
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @src(%base: !tt.ptr<i32>, %off64: i64) -> tensor<4xi32, #blocked> {
    %so = tt.splat %off64 : i64 -> tensor<4xi64, #blocked>
    %sb = tt.splat %base : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #blocked>
    %p = tt.addptr %sb, %so : tensor<4x!tt.ptr<i32>, #blocked>, tensor<4xi64, #blocked>
    %v = tt.load %p : tensor<4x!tt.ptr<i32>, #blocked>
    tt.return %v : tensor<4xi32, #blocked>
  }

  tt.func public @tgt(%base: !tt.ptr<i32>, %off64: i64) -> tensor<4xi32, #blocked> {
    %so = tt.splat %off64 : i64 -> tensor<4xi64, #blocked>
    %tr = arith.trunci %so : tensor<4xi64, #blocked> to tensor<4xi32, #blocked>
    %v = amdg.buffer_load %base[%tr] : !tt.ptr<i32> -> tensor<4xi32, #blocked>
    tt.return %v : tensor<4xi32, #blocked>
  }
}
