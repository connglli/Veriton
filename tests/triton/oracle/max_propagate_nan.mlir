// Upstream Triton regression: python/test/unit/language/test_standard.py (test_max_propagate_nan)
// 3-way check on 4x4 matrix with NaNs: GPU vs veriton-eval, GPU --diff vs maxnumf, and veriton-tv.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:1.0,5.0,9.0,0.0,0x7fc00000,-1.0,3.0,4.0,3.0,2.0,0x7fc00000,0x7fc00000,2.0,0x7fc00000,7.0,6.0 --arg=1=buf:f32:4 %s | grep -q "ORACLE_MATCH"
// RUN: not %triton-exec --diff %s %S/max_propagate_nan.tgt.mlir --arg=0=buf:f32:1.0,5.0,9.0,0.0,0x7fc00000,-1.0,3.0,4.0,3.0,2.0,0x7fc00000,0x7fc00000,2.0,0x7fc00000,7.0,6.0 --arg=1=buf:f32:4 | grep -q "GPU_DIFF"
// RUN: not %veriton-tv %s %S/max_propagate_nan.tgt.mlir | grep -q "Mismatch in global memory"
module {
  tt.func public @k_max_nan_all(%in_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>) {
    %c4 = arith.constant dense<4> : tensor<4x1xi32>
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %re0 = tt.expand_dims %r {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %row = arith.muli %re0, %c4 : tensor<4x1xi32>
    %re1 = tt.expand_dims %r {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %rb0 = tt.broadcast %row : tensor<4x1xi32> -> tensor<4x4xi32>
    %rb1 = tt.broadcast %re1 : tensor<1x4xi32> -> tensor<4x4xi32>
    %offs = arith.addi %rb0, %rb1 : tensor<4x4xi32>
    %ib = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<4x4x!tt.ptr<f32>>
    %ip = tt.addptr %ib, %offs : tensor<4x4x!tt.ptr<f32>>, tensor<4x4xi32>
    %a = tt.load %ip : tensor<4x4x!tt.ptr<f32>>
    %m = "tt.reduce"(%a) <{axis = 0 : i32}> ({
    ^bb0(%x: f32, %y: f32):
      %mx = arith.maximumf %x, %y : f32
      tt.reduce.return %mx : f32
    }) : (tensor<4x4xf32>) -> tensor<4xf32>
    %ob = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %op = tt.addptr %ob, %r : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %op, %m : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
