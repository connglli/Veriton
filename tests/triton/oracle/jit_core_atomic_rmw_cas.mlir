// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (atomic_add, atomic_max, atomic_cas)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:0,1,2,3 --arg=1=buf:i32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_atomic_ops(%ptr: !tt.ptr<i32>, %out_old: !tt.ptr<i32>) attributes {noinline = false} {
    %old2 = arith.constant dense<99> : tensor<4xi32>
    %cst = arith.constant dense<3> : tensor<4xi32>
    %old0 = arith.constant dense<1> : tensor<4xi32>
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %old0_0 = tt.splat %ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %old0_1 = tt.addptr %old0_0, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %old0_2 = arith.addi %offs, %old0 : tensor<4xi32>
    %old0_3 = tt.atomic_rmw add, acq_rel, gpu, %old0_1, %old0_2 : (tensor<4x!tt.ptr<i32>>, tensor<4xi32>) -> tensor<4xi32>
    %old1 = tt.atomic_rmw max, acq_rel, gpu, %old0_1, %cst : (tensor<4x!tt.ptr<i32>>, tensor<4xi32>) -> tensor<4xi32>
    %old2_4 = tt.atomic_cas acq_rel, gpu, %old0_1, %cst, %old2 : (tensor<4x!tt.ptr<i32>>, tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
    %0 = tt.splat %out_old : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %1 = tt.addptr %0, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %2 = arith.addi %old0_3, %old1 : tensor<4xi32>
    %3 = arith.addi %2, %old2_4 : tensor<4xi32>
    tt.store %1, %3 : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
