// Upstream Triton compiler pass test: test/TritonGPU/combine-select-if.mlir (chunk 0)
// Verifies --passes=tritongpu-combine-tensor-select-and-if preserves semantics (1 functions verified).
// PASSES: tritongpu-combine-tensor-select-and-if
// TEST-ARGS: --unroll=4
tt.func public @select_if_combine(%arg0: tensor<64xf32>, %dst_ptr: tensor<64x!tt.ptr<f32>>, %cnd: i1) {
  %cst = arith.constant dense<0.000000e+00> : tensor<64xf32>
  %cst_1 = arith.constant dense<1.000000e+00> : tensor<64xf32>
  %sel = arith.select %cnd, %cst, %cst_1 : tensor<64xf32>
  scf.if %cnd {
    tt.store %dst_ptr, %arg0 : tensor<64x!tt.ptr<f32>>
  }
  tt.store %dst_ptr, %sel : tensor<64x!tt.ptr<f32>>
  tt.return
}
