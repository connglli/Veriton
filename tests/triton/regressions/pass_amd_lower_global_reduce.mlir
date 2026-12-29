// Upstream Triton compiler pass test: test/TritonGPU/amd/amd-convert-tensor-ops.mlir (chunk 0)
// Verifies --passes=tritonamdgpu-lower-global-reduce preserves semantics (1 functions verified).
// PASSES: tritonamdgpu-lower-global-reduce
// TEST-ARGS: --unroll=4
#nv_slice = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked_res = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#padded_desc = #ttg.padded_shared<[32:+16] {order = [1, 0], shape = [1, 32]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
tt.func public @test_gather_i32(%desc: !tt.tensordesc<1x32xi8, #padded_desc>,
                                %indices: tensor<32xi32, #ttg.slice<{dim = 0, parent = #nv_slice}>>,
                                %y_off: i32) -> tensor<32x32xi8, #blocked_res> {
  %0 = tt.descriptor_gather %desc[%indices, %y_off] : (!tt.tensordesc<1x32xi8, #padded_desc>, tensor<32xi32, #ttg.slice<{dim = 0, parent = #nv_slice}>>, i32) -> tensor<32x32xi8, #blocked_res>
  tt.return %0 : tensor<32x32xi8, #blocked_res>
}
}
