// Upstream Triton compiled @triton.jit kernel: python/test/regression/test_functional_regressions.py (test_reverse_range)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:10,20,30,40,50,60,70,80 --arg=1=buf:f32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_reverse_range(%in_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>) attributes {noinline = false} {
    %x = arith.constant dense<4> : tensor<4xi32>
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %x_0 = arith.subi %x, %offs : tensor<4xi32>
    %x_1 = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %x_2 = tt.addptr %x_1, %x_0 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x_3 = tt.load %x_2 : tensor<4x!tt.ptr<f32>>
    %0 = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %1 = tt.addptr %0, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %1, %x_3 : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
