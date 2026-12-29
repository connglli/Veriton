// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (float/int bitcast sign flip preserving NaN payload)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:1.0,-2.5,0.0,0x7fc00000 --arg=1=buf:f32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_bitcast_and_shifts(%in_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>) attributes {noinline = false} {
    %flipped = arith.constant dense<-2147483648> : tensor<4xi32>
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %x = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %x_0 = tt.addptr %x, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x_1 = tt.load %x_0 : tensor<4x!tt.ptr<f32>>
    %bits = tt.bitcast %x_1 : tensor<4xf32> -> tensor<4xi32>
    %flipped_2 = arith.xori %bits, %flipped : tensor<4xi32>
    %y = tt.bitcast %flipped_2 : tensor<4xi32> -> tensor<4xf32>
    %0 = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %1 = tt.addptr %0, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %1, %y : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
