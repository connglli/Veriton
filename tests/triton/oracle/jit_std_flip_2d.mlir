// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_standard.py (test_flip 2D dim=1)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:4,1,3,2,9,5,8,6 --arg=1=buf:i32:8 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_flip_2d(%in_ptr: !tt.ptr<i32>, %out_ptr: !tt.ptr<i32>) attributes {noinline = false} {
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
    %y = tt.reshape %x_9 : tensor<2x4xi32> -> tensor<2x2x2xi32>
    %y_10 = "tt.reduce"(%y) <{axis = 1 : i32}> ({
    ^bb0(%y_19: i32, %y_20: i32):
      %y_21 = arith.xori %y_19, %y_20 : i32
      tt.reduce.return %y_21 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %y_11 = tt.expand_dims %y_10 {axis = 1 : i32} : tensor<2x2xi32> -> tensor<2x1x2xi32>
    %y_12 = tt.broadcast %y_11 : tensor<2x1x2xi32> -> tensor<2x2x2xi32>
    %y_13 = arith.xori %y, %y_12 : tensor<2x2x2xi32>
    %y_14 = "tt.reduce"(%y_13) <{axis = 2 : i32}> ({
    ^bb0(%y_19: i32, %y_20: i32):
      %y_21 = arith.xori %y_19, %y_20 : i32
      tt.reduce.return %y_21 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %y_15 = tt.expand_dims %y_14 {axis = 2 : i32} : tensor<2x2xi32> -> tensor<2x2x1xi32>
    %y_16 = tt.broadcast %y_15 : tensor<2x2x1xi32> -> tensor<2x2x2xi32>
    %y_17 = arith.xori %y_13, %y_16 : tensor<2x2x2xi32>
    %x_18 = tt.reshape %y_17 : tensor<2x2x2xi32> -> tensor<2x4xi32>
    %0 = tt.splat %out_ptr : !tt.ptr<i32> -> tensor<2x4x!tt.ptr<i32>>
    %1 = tt.addptr %0, %offs_7 : tensor<2x4x!tt.ptr<i32>>, tensor<2x4xi32>
    tt.store %1, %x_18 : tensor<2x4x!tt.ptr<i32>>
    tt.return
  }
}
