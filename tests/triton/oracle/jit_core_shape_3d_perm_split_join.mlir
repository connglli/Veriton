// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (3D reshape + permute + split + join + ravel)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 --arg=1=buf:i32:16 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_shape_3d_permute_split_join(%in_ptr: !tt.ptr<i32>, %out_ptr: !tt.ptr<i32>) attributes {noinline = false} {
    %offs = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %x = tt.splat %in_ptr : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %x_0 = tt.addptr %x, %offs : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %x_1 = tt.load %x_0 : tensor<16x!tt.ptr<i32>>
    %x3 = tt.reshape %x_1 : tensor<16xi32> -> tensor<2x2x4xi32>
    %xp = tt.trans %x3 {order = array<i32: 2, 0, 1>} : tensor<2x2x4xi32> -> tensor<4x2x2xi32>
    %outLHS, %outRHS = tt.split %xp : tensor<4x2x2xi32> -> tensor<4x2xi32>
    %j = tt.join %outRHS, %outLHS : tensor<4x2xi32> -> tensor<4x2x2xi32>
    %r = tt.reshape %j : tensor<4x2x2xi32> -> tensor<16xi32>
    %0 = tt.splat %out_ptr : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %1 = tt.addptr %0, %offs : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    tt.store %1, %r : tensor<16x!tt.ptr<i32>>
    tt.return
  }
}
