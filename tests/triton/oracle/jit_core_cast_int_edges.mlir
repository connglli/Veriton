// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (f32 -> i32 and u32 casts)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:0.0,1.9,42.5,1000.0 --arg=1=buf:i32:4 --arg=2=buf:i32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_cast_int_saturate_edge(%f_ptr: !tt.ptr<f32>, %o_i32: !tt.ptr<i32>, %o_u32: !tt.ptr<i32>) attributes {noinline = false} {
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %x = tt.splat %f_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %x_0 = tt.addptr %x, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x_1 = tt.load %x_0 : tensor<4x!tt.ptr<f32>>
    %0 = tt.splat %o_i32 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %1 = tt.addptr %0, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %2 = arith.fptosi %x_1 : tensor<4xf32> to tensor<4xi32>
    tt.store %1, %2 : tensor<4x!tt.ptr<i32>>
    %3 = tt.splat %o_u32 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %4 = tt.addptr %3, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %5 = arith.fptoui %x_1 : tensor<4xf32> to tensor<4xi32>
    tt.store %4, %5 : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
