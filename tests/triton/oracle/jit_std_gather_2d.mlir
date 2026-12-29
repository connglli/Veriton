// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (2D tl.gather axis=1)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:10,20,30,40,50,60,70,80 --arg=1=buf:i32:3,2,1,0,1,0,3,2 --arg=2=buf:i32:8 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_gather_2d(%in_ptr: !tt.ptr<i32>, %idx_ptr: !tt.ptr<i32>, %out_ptr: !tt.ptr<i32>) attributes {noinline = false} {
    %offs = arith.constant dense<4> : tensor<2x1xi32>
    %offs_0 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
    %offs_1 = tt.expand_dims %offs_0 {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %offs_2 = arith.muli %offs_1, %offs : tensor<2x1xi32>
    %offs_3 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %offs_4 = tt.expand_dims %offs_3 {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %offs_5 = tt.broadcast %offs_2 : tensor<2x1xi32> -> tensor<2x4xi32>
    %offs_6 = tt.broadcast %offs_4 : tensor<1x4xi32> -> tensor<2x4xi32>
    %offs_7 = arith.addi %offs_5, %offs_6 : tensor<2x4xi32>
    %x = tt.splat %in_ptr : !tt.ptr<i32> -> tensor<2x4x!tt.ptr<i32>>
    %x_8 = tt.addptr %x, %offs_7 : tensor<2x4x!tt.ptr<i32>>, tensor<2x4xi32>
    %x_9 = tt.load %x_8 : tensor<2x4x!tt.ptr<i32>>
    %idx = tt.splat %idx_ptr : !tt.ptr<i32> -> tensor<2x4x!tt.ptr<i32>>
    %idx_10 = tt.addptr %idx, %offs_7 : tensor<2x4x!tt.ptr<i32>>, tensor<2x4xi32>
    %idx_11 = tt.load %idx_10 : tensor<2x4x!tt.ptr<i32>>
    %y = tt.gather %x_9[%idx_11] {axis = 1 : i32} : (tensor<2x4xi32>, tensor<2x4xi32>) -> tensor<2x4xi32>
    %0 = tt.splat %out_ptr : !tt.ptr<i32> -> tensor<2x4x!tt.ptr<i32>>
    %1 = tt.addptr %0, %offs_7 : tensor<2x4x!tt.ptr<i32>>, tensor<2x4xi32>
    tt.store %1, %y : tensor<2x4x!tt.ptr<i32>>
    tt.return
  }
}
