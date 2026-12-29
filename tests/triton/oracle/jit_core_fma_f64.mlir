// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (f64 tl.fma cancellation precision)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f64:1.0000001,-2.5,3.0,0.0 --arg=1=buf:f64:1.0000001,4.0,-0.5,1.0 --arg=2=buf:f64:-1.0,0.25,1.5,-0.0 --arg=3=buf:f64:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_fma_f64(%a_ptr: !tt.ptr<f64>, %b_ptr: !tt.ptr<f64>, %c_ptr: !tt.ptr<f64>, %out_ptr: !tt.ptr<f64>) attributes {noinline = false} {
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %a = tt.splat %a_ptr : !tt.ptr<f64> -> tensor<4x!tt.ptr<f64>>
    %a_0 = tt.addptr %a, %offs : tensor<4x!tt.ptr<f64>>, tensor<4xi32>
    %a_1 = tt.load %a_0 : tensor<4x!tt.ptr<f64>>
    %b = tt.splat %b_ptr : !tt.ptr<f64> -> tensor<4x!tt.ptr<f64>>
    %b_2 = tt.addptr %b, %offs : tensor<4x!tt.ptr<f64>>, tensor<4xi32>
    %b_3 = tt.load %b_2 : tensor<4x!tt.ptr<f64>>
    %c = tt.splat %c_ptr : !tt.ptr<f64> -> tensor<4x!tt.ptr<f64>>
    %c_4 = tt.addptr %c, %offs : tensor<4x!tt.ptr<f64>>, tensor<4xi32>
    %c_5 = tt.load %c_4 : tensor<4x!tt.ptr<f64>>
    %0 = tt.splat %out_ptr : !tt.ptr<f64> -> tensor<4x!tt.ptr<f64>>
    %1 = tt.addptr %0, %offs : tensor<4x!tt.ptr<f64>>, tensor<4xi32>
    %2 = math.fma %a_1, %b_3, %c_5 : tensor<4xf64>
    tt.store %1, %2 : tensor<4x!tt.ptr<f64>>
    tt.return
  }
}
