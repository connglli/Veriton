// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_standard.py (argmax tie_break_left=False)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:1.0,5.0,5.0,2.0 --arg=1=buf:i32:1 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_argmax_tie(%in_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<i32>) attributes {noinline = false} {
    %indices = arith.constant dense<2147483647> : tensor<4xi32>
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %x = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %x_0 = tt.addptr %x, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x_1 = tt.load %x_0 : tensor<4x!tt.ptr<f32>>
    %value = "tt.reduce"(%x_1) <{axis = 0 : i32}> ({
    ^bb0(%idx: f32, %idx_8: f32):
      %value_9 = arith.maxnumf %idx, %idx_8 : f32
      tt.reduce.return %value_9 : f32
    }) : (tensor<4xf32>) -> f32
    %matches = tt.splat %value : f32 -> tensor<4xf32>
    %matches_2 = arith.cmpf oeq, %x_1, %matches : tensor<4xf32>
    %matches_3 = arith.cmpf oeq, %value, %value : f32
    %matches_4 = arith.cmpf une, %x_1, %x_1 : tensor<4xf32>
    %matches_5 = tt.splat %matches_3 : i1 -> tensor<4xi1>
    %matches_6 = arith.select %matches_5, %matches_2, %matches_4 : tensor<4xi1>, tensor<4xi1>
    %indices_7 = arith.select %matches_6, %offs, %indices : tensor<4xi1>, tensor<4xi32>
    %index = "tt.reduce"(%indices_7) <{axis = 0 : i32}> ({
    ^bb0(%idx: i32, %idx_8: i32):
      %index_9 = arith.minsi %idx, %idx_8 : i32
      tt.reduce.return %index_9 : i32
    }) : (tensor<4xi32>) -> i32
    tt.store %out_ptr, %index : !tt.ptr<i32>
    tt.return
  }
}
