// Upstream Triton compiler pass test: test/Triton/rewrite-tensor-descriptor-to-pointer.mlir (chunk 1)
// Verifies --passes=triton-rewrite-tensor-descriptor-to-pointer preserves semantics (1 functions verified).
// PASSES: triton-rewrite-tensor-descriptor-to-pointer
// TEST-ARGS: --unroll=4
module {
  tt.func public @dynamic_shape(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: i32) -> tensor<16xf32> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %0 = tt.make_tensor_descriptor %arg0, [%arg1], [%c1_i64] : <f32>, <16xf32>
    %1 = tt.descriptor_load %0[%c0_i32] : !tt.tensordesc<16xf32> -> tensor<16xf32>
    tt.return %1 : tensor<16xf32>
  }
}
