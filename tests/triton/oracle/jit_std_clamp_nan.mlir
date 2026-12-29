// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (tl.clamp PropagateNan.ALL vs NONE)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:0x7fc00000,-5.0,2.0,10.0 --arg=1=buf:f32:0.0,0.0,0.0,0.0 --arg=2=buf:f32:5.0,5.0,5.0,5.0 --arg=3=buf:f32:4 --arg=4=buf:f32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_clamp_nan(%x_ptr: !tt.ptr<f32>, %lo_ptr: !tt.ptr<f32>, %hi_ptr: !tt.ptr<f32>, %out_all: !tt.ptr<f32>, %out_none: !tt.ptr<f32>) attributes {noinline = false} {
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %x = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %x_0 = tt.addptr %x, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x_1 = tt.load %x_0 : tensor<4x!tt.ptr<f32>>
    %lo = tt.splat %lo_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %lo_2 = tt.addptr %lo, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %lo_3 = tt.load %lo_2 : tensor<4x!tt.ptr<f32>>
    %hi = tt.splat %hi_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %hi_4 = tt.addptr %hi, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %hi_5 = tt.load %hi_4 : tensor<4x!tt.ptr<f32>>
    %0 = tt.splat %out_all : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %1 = tt.addptr %0, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %2 = tt.clampf %x_1, %lo_3, %hi_5, propagateNan = all : tensor<4xf32>
    tt.store %1, %2 : tensor<4x!tt.ptr<f32>>
    %3 = tt.splat %out_none : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %4 = tt.addptr %3, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %5 = tt.clampf %x_1, %lo_3, %hi_5, propagateNan = none : tensor<4xf32>
    tt.store %4, %5 : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
