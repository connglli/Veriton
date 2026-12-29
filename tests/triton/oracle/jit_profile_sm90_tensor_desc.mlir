// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_tensor_descriptor.py (frontend-emitted 2D tensor descriptor load/store)
// REQUIRES: triton-python
// RUN: %triton-exec --compile-only --profile=sm90 %s | grep -q "COMPILED profile=sm90"
// RUN: %veriton-tv --passes=triton-rewrite-tensor-descriptor-to-pointer,canonicalize %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_tensor_desc_2d(%in_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>, %M: i32, %N: i32) attributes {noinline = false} {
    %cst = arith.constant dense<1.000000e+00> : tensor<16x16xf32>
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %in_desc = arith.extsi %N : i32 to i64
    %in_desc_0 = tt.make_tensor_descriptor %in_ptr, [%M, %N], [%in_desc, %c1_i64] : <f32>, <16x16xf32>
    %out_desc = tt.make_tensor_descriptor %out_ptr, [%M, %N], [%in_desc, %c1_i64] : <f32>, <16x16xf32>
    %x = tt.descriptor_load %in_desc_0[%c0_i32, %c0_i32] : !tt.tensordesc<16x16xf32> -> tensor<16x16xf32>
    %0 = arith.addf %x, %cst : tensor<16x16xf32>
    tt.descriptor_store %out_desc[%c0_i32, %c0_i32], %0 : !tt.tensordesc<16x16xf32>, tensor<16x16xf32>
    tt.return
  }
}
