// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (tl.fdiv ieee_rounding=True + subnormals)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:1.0,-3.0,0x00000001,0x80000000 --arg=1=buf:f32:3.0,7.0,2.0,1.0 --arg=2=buf:f32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_fdiv_ieee_and_subnorm(%a_ptr: !tt.ptr<f32>, %b_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>) attributes {noinline = false} {
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %a = tt.splat %a_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %a_0 = tt.addptr %a, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %a_1 = tt.load %a_0 : tensor<4x!tt.ptr<f32>>
    %b = tt.splat %b_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %b_2 = tt.addptr %b, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %b_3 = tt.load %b_2 : tensor<4x!tt.ptr<f32>>
    %0 = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %1 = tt.addptr %0, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %2 = tt.precise_divf %a_1, %b_3 : tensor<4xf32>
    tt.store %1, %2 : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
