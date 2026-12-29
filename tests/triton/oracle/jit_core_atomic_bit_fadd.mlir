// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (atomic_xchg/and/or/xor/min + f32 atomic_add)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:5,6,7,8 --arg=1=buf:f32:1.0,2.0,-3.0,0.5 --arg=2=buf:i32:4 --arg=3=buf:f32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_atomic_bit_fadd(%ip_ptr: !tt.ptr<i32>, %fp_ptr: !tt.ptr<f32>, %out_i: !tt.ptr<i32>, %out_f: !tt.ptr<f32>) attributes {noinline = false} {
    %f0 = arith.constant dense<1.500000e+00> : tensor<4xf32>
    %v3 = arith.constant dense<3> : tensor<4xi32>
    %v2 = arith.constant dense<8> : tensor<4xi32>
    %v1 = arith.constant dense<7> : tensor<4xi32>
    %cst = arith.constant dense<10> : tensor<4xi32>
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %v0 = tt.splat %ip_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %v0_0 = tt.addptr %v0, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %v0_1 = arith.addi %offs, %cst : tensor<4xi32>
    %v0_2 = tt.atomic_rmw exch, acq_rel, gpu, %v0_0, %v0_1 : (tensor<4x!tt.ptr<i32>>, tensor<4xi32>) -> tensor<4xi32>
    %v1_3 = tt.atomic_rmw and, acq_rel, gpu, %v0_0, %v1 : (tensor<4x!tt.ptr<i32>>, tensor<4xi32>) -> tensor<4xi32>
    %v2_4 = tt.atomic_rmw or, acq_rel, gpu, %v0_0, %v2 : (tensor<4x!tt.ptr<i32>>, tensor<4xi32>) -> tensor<4xi32>
    %v3_5 = tt.atomic_rmw xor, acq_rel, gpu, %v0_0, %v3 : (tensor<4x!tt.ptr<i32>>, tensor<4xi32>) -> tensor<4xi32>
    %v4 = tt.atomic_rmw min, acq_rel, gpu, %v0_0, %cst : (tensor<4x!tt.ptr<i32>>, tensor<4xi32>) -> tensor<4xi32>
    %0 = tt.splat %out_i : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %1 = tt.addptr %0, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %2 = arith.addi %v0_2, %v1_3 : tensor<4xi32>
    %3 = arith.addi %2, %v2_4 : tensor<4xi32>
    %4 = arith.addi %3, %v3_5 : tensor<4xi32>
    %5 = arith.addi %4, %v4 : tensor<4xi32>
    tt.store %1, %5 : tensor<4x!tt.ptr<i32>>
    %f0_6 = tt.splat %fp_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %f0_7 = tt.addptr %f0_6, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %f0_8 = tt.atomic_rmw fadd, acq_rel, gpu, %f0_7, %f0 : (tensor<4x!tt.ptr<f32>>, tensor<4xf32>) -> tensor<4xf32>
    %6 = tt.splat %out_f : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %7 = tt.addptr %6, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %7, %f0_8 : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
