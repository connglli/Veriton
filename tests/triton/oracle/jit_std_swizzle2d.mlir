// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_standard.py (test_swizzle2d)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:16 --arg=1=buf:i32:16 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_swizzle2d(%out_i: !tt.ptr<i32>, %out_j: !tt.ptr<i32>) attributes {noinline = false} {
    %cst = arith.constant dense<8> : tensor<4x4xi32>
    %cst_0 = arith.constant dense<2> : tensor<4x4xi32>
    %size_g = arith.constant dense<4> : tensor<4x4xi32>
    %cst_1 = arith.constant dense<4> : tensor<4x1xi32>
    %ii = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %ii_2 = tt.expand_dims %ii {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %jj = tt.expand_dims %ii {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %ij = arith.muli %ii_2, %cst_1 : tensor<4x1xi32>
    %ij_3 = tt.broadcast %ij : tensor<4x1xi32> -> tensor<4x4xi32>
    %ij_4 = tt.broadcast %jj : tensor<1x4xi32> -> tensor<4x4xi32>
    %ij_5 = arith.addi %ij_3, %ij_4 : tensor<4x4xi32>
    %group_id = arith.divsi %ij_5, %cst : tensor<4x4xi32>
    %off_i = arith.muli %group_id, %cst_0 : tensor<4x4xi32>
    %size_g_6 = arith.subi %size_g, %off_i : tensor<4x4xi32>
    %size_g_7 = arith.minsi %size_g_6, %cst_0 : tensor<4x4xi32>
    %ij_8 = arith.remsi %ij_5, %cst : tensor<4x4xi32>
    %new_i = arith.remsi %ij_8, %size_g_7 : tensor<4x4xi32>
    %new_i_9 = arith.addi %off_i, %new_i : tensor<4x4xi32>
    %new_j = arith.divsi %ij_8, %size_g_7 : tensor<4x4xi32>
    %0 = tt.splat %out_i : !tt.ptr<i32> -> tensor<4x4x!tt.ptr<i32>>
    %1 = tt.addptr %0, %ij_5 : tensor<4x4x!tt.ptr<i32>>, tensor<4x4xi32>
    tt.store %1, %new_i_9 : tensor<4x4x!tt.ptr<i32>>
    %2 = tt.splat %out_j : !tt.ptr<i32> -> tensor<4x4x!tt.ptr<i32>>
    %3 = tt.addptr %2, %ij_5 : tensor<4x4x!tt.ptr<i32>>, tensor<4x4xi32>
    tt.store %3, %new_j : tensor<4x4x!tt.ptr<i32>>
    tt.return
  }
}
