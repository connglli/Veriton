// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_standard.py (test_max_propagate_nan / test_min_propagate_nan)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:0x7fc00000,-5.0,2.0,10.0 --arg=1=buf:f32:1 --arg=2=buf:f32:1 --arg=3=buf:f32:1 --arg=4=buf:f32:1 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_max_min_prop_nan(%x_ptr: !tt.ptr<f32>, %out_max_all: !tt.ptr<f32>, %out_max_none: !tt.ptr<f32>, %out_min_all: !tt.ptr<f32>, %out_min_none: !tt.ptr<f32>) attributes {noinline = false} {
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %x = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %x_0 = tt.addptr %x, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x_1 = tt.load %x_0 : tensor<4x!tt.ptr<f32>>
    %value = "tt.reduce"(%x_1) <{axis = 0 : i32}> ({
    ^bb0(%arg5: f32, %arg6: f32):
      %value_5 = arith.maximumf %arg5, %arg6 : f32
      tt.reduce.return %value_5 : f32
    }) : (tensor<4xf32>) -> f32
    tt.store %out_max_all, %value : !tt.ptr<f32>
    %value_2 = "tt.reduce"(%x_1) <{axis = 0 : i32}> ({
    ^bb0(%arg5: f32, %arg6: f32):
      %value_5 = arith.maxnumf %arg5, %arg6 : f32
      tt.reduce.return %value_5 : f32
    }) : (tensor<4xf32>) -> f32
    tt.store %out_max_none, %value_2 : !tt.ptr<f32>
    %value_3 = "tt.reduce"(%x_1) <{axis = 0 : i32}> ({
    ^bb0(%arg5: f32, %arg6: f32):
      %value_5 = arith.minimumf %arg5, %arg6 : f32
      tt.reduce.return %value_5 : f32
    }) : (tensor<4xf32>) -> f32
    tt.store %out_min_all, %value_3 : !tt.ptr<f32>
    %value_4 = "tt.reduce"(%x_1) <{axis = 0 : i32}> ({
    ^bb0(%arg5: f32, %arg6: f32):
      %value_5 = arith.minnumf %arg5, %arg6 : f32
      tt.reduce.return %value_5 : f32
    }) : (tensor<4xf32>) -> f32
    tt.store %out_min_none, %value_4 : !tt.ptr<f32>
    tt.return
  }
}
