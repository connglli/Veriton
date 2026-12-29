// Upstream Triton compiler pass test: test/TritonNvidiaGPU/optimize_cta_locality.mlir (chunk 0)
// Verifies --passes=triton-nvidia-gpu-optimize-cta-locality preserves semantics (2 functions verified).
// PASSES: triton-nvidia-gpu-optimize-cta-locality
// TEST-ARGS: --unroll=4
#orig = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[0, 1], [0, 2]]}>
#planned = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[0, 1], [1, 0]]}>
#offsets = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0], [0]]}>
#offsets_split = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[1], [2]]}>

module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @descriptor_scatter_keeps_offsets_layout(%desc: !tt.tensordesc<1x128xf32>, %y: i32, %src: tensor<128x128xf32, #planned>) {
    %x = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #offsets>
    %converted = ttg.convert_layout %src : tensor<128x128xf32, #planned> -> tensor<128x128xf32, #orig>
    tt.descriptor_scatter %desc[%x, %y], %converted : !tt.tensordesc<1x128xf32>, tensor<128xi32, #offsets>, i32, tensor<128x128xf32, #orig>
    tt.return
  }

  tt.func @descriptor_scatter_does_not_propagate_offsets_layout(%desc: !tt.tensordesc<1x128xf32>, %y: i32) {
    %x = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #offsets_split>
    %converted = ttg.convert_layout %x : tensor<128xi32, #offsets_split> -> tensor<128xi32, #offsets>
    %data = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #orig>
    tt.descriptor_scatter %desc[%converted, %y], %data : !tt.tensordesc<1x128xf32>, tensor<128xi32, #offsets>, i32, tensor<128x128xf32, #orig>
    tt.return
  }
}
