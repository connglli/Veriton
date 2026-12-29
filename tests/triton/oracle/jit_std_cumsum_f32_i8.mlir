// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (cumsum f32 and i8 wraparound)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:1.5,-0.5,2.25,4.0 --arg=1=buf:i8:100,50,20,-10 --arg=2=buf:f32:4 --arg=3=buf:i8:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_cumsum_f32_i8(%fp_ptr: !tt.ptr<f32>, %i8_ptr: !tt.ptr<i8>, %ofp: !tt.ptr<f32>, %oi8: !tt.ptr<i8>) attributes {noinline = false} {
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %fp = tt.splat %fp_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %fp_0 = tt.addptr %fp, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %fp_1 = tt.load %fp_0 : tensor<4x!tt.ptr<f32>>
    %b = tt.splat %i8_ptr : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %b_2 = tt.addptr %b, %offs : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %b_3 = tt.load %b_2 : tensor<4x!tt.ptr<i8>>
    %0 = tt.splat %ofp : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %1 = tt.addptr %0, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %2 = "tt.scan"(%fp_1) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%arg4: f32, %arg5: f32):
      %7 = arith.addf %arg4, %arg5 : f32
      tt.scan.return %7 : f32
    }) : (tensor<4xf32>) -> tensor<4xf32>
    tt.store %1, %2 : tensor<4x!tt.ptr<f32>>
    %3 = tt.splat %oi8 : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %4 = tt.addptr %3, %offs : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %input = arith.extsi %b_3 : tensor<4xi8> to tensor<4xi32>
    %5 = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%arg4: i32, %arg5: i32):
      %7 = arith.addi %arg4, %arg5 : i32
      tt.scan.return %7 : i32
    }) : (tensor<4xi32>) -> tensor<4xi32>
    %6 = arith.trunci %5 : tensor<4xi32> to tensor<4xi8>
    tt.store %4, %6 : tensor<4x!tt.ptr<i8>>
    tt.return
  }
}
