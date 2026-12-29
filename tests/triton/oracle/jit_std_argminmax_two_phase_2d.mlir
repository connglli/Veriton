// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_standard.py (test_argminmax_two_phase 2D max with return_indices)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:1,5,5,2,9,1,9,0,-3,-1,-1,-2,4,4,4,4 --arg=1=buf:f32:4 --arg=2=buf:i32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_argminmax_two_phase_2d(%in_ptr: !tt.ptr<f32>, %o_val: !tt.ptr<f32>, %o_idx: !tt.ptr<i32>) attributes {noinline = false} {
    %indices = arith.constant dense<2147483647> : tensor<4x4xi32>
    %offs = arith.constant dense<4> : tensor<4x1xi32>
    %offs_0 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %offs_1 = tt.expand_dims %offs_0 {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %offs_2 = arith.muli %offs_1, %offs : tensor<4x1xi32>
    %offs_3 = tt.expand_dims %offs_0 {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %offs_4 = tt.broadcast %offs_2 : tensor<4x1xi32> -> tensor<4x4xi32>
    %offs_5 = tt.broadcast %offs_3 : tensor<1x4xi32> -> tensor<4x4xi32>
    %offs_6 = arith.addi %offs_4, %offs_5 : tensor<4x4xi32>
    %x = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<4x4x!tt.ptr<f32>>
    %x_7 = tt.addptr %x, %offs_6 : tensor<4x4x!tt.ptr<f32>>, tensor<4x4xi32>
    %x_8 = tt.load %x_7 : tensor<4x4x!tt.ptr<f32>>
    %value = "tt.reduce"(%x_8) <{axis = 1 : i32}> ({
    ^bb0(%arg3: f32, %arg4: f32):
      %value_16 = arith.maxnumf %arg3, %arg4 : f32
      tt.reduce.return %value_16 : f32
    }) : (tensor<4x4xf32>) -> tensor<4xf32>
    %value_9 = tt.expand_dims %value {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
    %matches = tt.broadcast %value_9 : tensor<4x1xf32> -> tensor<4x4xf32>
    %matches_10 = arith.cmpf oeq, %x_8, %matches : tensor<4x4xf32>
    %matches_11 = arith.cmpf oeq, %value_9, %value_9 : tensor<4x1xf32>
    %matches_12 = arith.cmpf une, %x_8, %x_8 : tensor<4x4xf32>
    %matches_13 = tt.broadcast %matches_11 : tensor<4x1xi1> -> tensor<4x4xi1>
    %matches_14 = arith.select %matches_13, %matches_10, %matches_12 : tensor<4x4xi1>, tensor<4x4xi1>
    %indices_15 = arith.select %matches_14, %offs_5, %indices : tensor<4x4xi1>, tensor<4x4xi32>
    %index = "tt.reduce"(%indices_15) <{axis = 1 : i32}> ({
    ^bb0(%arg3: i32, %arg4: i32):
      %index_16 = arith.minsi %arg3, %arg4 : i32
      tt.reduce.return %index_16 : i32
    }) : (tensor<4x4xi32>) -> tensor<4xi32>
    %0 = tt.splat %o_val : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %1 = tt.addptr %0, %offs_0 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %1, %value : tensor<4x!tt.ptr<f32>>
    %2 = tt.splat %o_idx : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %3 = tt.addptr %2, %offs_0 : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %3, %index : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
