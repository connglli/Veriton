// Upstream Triton compiler pass test: test/Analysis/test-membar.mlir (chunk 1)
// Verifies --passes=convert-scf-to-cf,allocate-shared-memory preserves semantics (1 functions verified).
// PASSES: convert-scf-to-cf,allocate-shared-memory
// TEST-ARGS: --unroll=4
#block0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#block1 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
!tile = tensor<16x16xf16, #blocked>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  tt.func @barrier_between_warp_sync_convert_and_read(%src: tensor<32x!tt.ptr<f32>, #block0>) {
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<16x16xf16, #shared, #ttg.shared_memory, mutable>
    %c = arith.constant dense<0.0> : !tile
    ttg.local_store %c, %alloc : !tile -> !ttg.memdesc<16x16xf16, #shared, #ttg.shared_memory, mutable>
    %cvt = ttg.convert_layout %src : tensor<32x!tt.ptr<f32>, #block0> -> tensor<32x!tt.ptr<f32>, #block1>
    %ld = ttg.local_load %alloc : !ttg.memdesc<16x16xf16, #shared, #ttg.shared_memory, mutable> -> !tile
    tt.return
  }
}
