// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_standard.py (2D argmin with ties)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:2.0,1.0,1.0,3.0,0.0,-1.0,-1.0,2.0 --arg=1=buf:i32:2 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_argmin_2d(%in_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<i32>) attributes {noinline = false} {
    %indices = arith.constant dense<2147483647> : tensor<2x4xi32>
    %offs = arith.constant dense<4> : tensor<2x1xi32>
    %offs_0 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
    %offs_1 = tt.expand_dims %offs_0 {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %offs_2 = arith.muli %offs_1, %offs : tensor<2x1xi32>
    %offs_3 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %offs_4 = tt.expand_dims %offs_3 {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %offs_5 = tt.broadcast %offs_2 : tensor<2x1xi32> -> tensor<2x4xi32>
    %offs_6 = tt.broadcast %offs_4 : tensor<1x4xi32> -> tensor<2x4xi32>
    %offs_7 = arith.addi %offs_5, %offs_6 : tensor<2x4xi32>
    %x = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<2x4x!tt.ptr<f32>>
    %x_8 = tt.addptr %x, %offs_7 : tensor<2x4x!tt.ptr<f32>>, tensor<2x4xi32>
    %x_9 = tt.load %x_8 : tensor<2x4x!tt.ptr<f32>>
    %value = "tt.reduce"(%x_9) <{axis = 1 : i32}> ({
    ^bb0(%idx: f32, %idx_17: f32):
      %value_18 = arith.minnumf %idx, %idx_17 : f32
      tt.reduce.return %value_18 : f32
    }) : (tensor<2x4xf32>) -> tensor<2xf32>
    %value_10 = tt.expand_dims %value {axis = 1 : i32} : tensor<2xf32> -> tensor<2x1xf32>
    %matches = tt.broadcast %value_10 : tensor<2x1xf32> -> tensor<2x4xf32>
    %matches_11 = arith.cmpf oeq, %x_9, %matches : tensor<2x4xf32>
    %matches_12 = arith.cmpf oeq, %value_10, %value_10 : tensor<2x1xf32>
    %matches_13 = arith.cmpf une, %x_9, %x_9 : tensor<2x4xf32>
    %matches_14 = tt.broadcast %matches_12 : tensor<2x1xi1> -> tensor<2x4xi1>
    %matches_15 = arith.select %matches_14, %matches_11, %matches_13 : tensor<2x4xi1>, tensor<2x4xi1>
    %indices_16 = arith.select %matches_15, %offs_6, %indices : tensor<2x4xi1>, tensor<2x4xi32>
    %index = "tt.reduce"(%indices_16) <{axis = 1 : i32}> ({
    ^bb0(%idx: i32, %idx_17: i32):
      %index_18 = arith.minsi %idx, %idx_17 : i32
      tt.reduce.return %index_18 : i32
    }) : (tensor<2x4xi32>) -> tensor<2xi32>
    %0 = tt.splat %out_ptr : !tt.ptr<i32> -> tensor<2x!tt.ptr<i32>>
    %1 = tt.addptr %0, %offs_0 : tensor<2x!tt.ptr<i32>>, tensor<2xi32>
    tt.store %1, %index : tensor<2x!tt.ptr<i32>>
    tt.return
  }
}
