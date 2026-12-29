// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (tl.fma, tl.div_rn, tl.sqrt_rn, floor, ceil)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:4.0,-9.0,1.5,0.25 --arg=1=buf:f32:2.0,3.0,-0.5,4.0 --arg=2=buf:f32:1.0,-1.0,0.25,0.0 --arg=3=buf:f32:4 --arg=4=buf:f32:4 --arg=5=buf:f32:4 --arg=6=buf:f32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_fma_div_sqrt(%a_ptr: !tt.ptr<f32>, %b_ptr: !tt.ptr<f32>, %c_ptr: !tt.ptr<f32>, %o1: !tt.ptr<f32>, %o2: !tt.ptr<f32>, %o3: !tt.ptr<f32>, %o4: !tt.ptr<f32>) attributes {noinline = false} {
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %a = tt.splat %a_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %a_0 = tt.addptr %a, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %a_1 = tt.load %a_0 : tensor<4x!tt.ptr<f32>>
    %b = tt.splat %b_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %b_2 = tt.addptr %b, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %b_3 = tt.load %b_2 : tensor<4x!tt.ptr<f32>>
    %c = tt.splat %c_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %c_4 = tt.addptr %c, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %c_5 = tt.load %c_4 : tensor<4x!tt.ptr<f32>>
    %0 = tt.splat %o1 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %1 = tt.addptr %0, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %2 = math.fma %a_1, %b_3, %c_5 : tensor<4xf32>
    tt.store %1, %2 : tensor<4x!tt.ptr<f32>>
    %3 = tt.splat %o2 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %4 = tt.addptr %3, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %5 = tt.precise_divf %a_1, %b_3 : tensor<4xf32>
    tt.store %4, %5 : tensor<4x!tt.ptr<f32>>
    %6 = tt.splat %o3 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %7 = tt.addptr %6, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %8 = math.absf %a_1 : tensor<4xf32>
    %9 = tt.precise_sqrt %8 : tensor<4xf32>
    tt.store %7, %9 : tensor<4x!tt.ptr<f32>>
    %10 = tt.splat %o4 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %11 = tt.addptr %10, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %12 = math.floor %a_1 : tensor<4xf32>
    %13 = math.ceil %b_3 : tensor<4xf32>
    %14 = arith.addf %12, %13 : tensor<4xf32>
    tt.store %11, %14 : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
