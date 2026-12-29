// Upstream Triton regression: python/test/unit/language/test_core.py (issue #10697)
// 3-way check on [nan, 6.0, 8.0]: GPU vs veriton-eval, GPU --diff vs buggy maximumf, and veriton-tv.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:0x7fc00000,6.0,8.0,0.0 --arg=1=buf:f32:1 --arg=2=buf:i32:1 %s | grep -q "ORACLE_MATCH"
// RUN: not %triton-exec --diff %s %S/issue10697_argmax_fast_nan.tgt.mlir --arg=0=buf:f32:0x7fc00000,6.0,8.0,0.0 --arg=1=buf:f32:1 --arg=2=buf:i32:1 | grep -q "GPU_DIFF"
// RUN: not %veriton-tv %s %S/issue10697_argmax_fast_nan.tgt.mlir | grep -q "Mismatch in global memory"
module {
  tt.func public @k_argmax_fast_nan(%x_ptr: !tt.ptr<f32>, %val_ptr: !tt.ptr<f32>, %idx_ptr: !tt.ptr<i32>) {
    %inf_idx = arith.constant dense<2147483647> : tensor<4xi32>
    %ninf = arith.constant dense<0xFF800000> : tensor<4xf32>
    %c3 = arith.constant dense<3> : tensor<4xi32>
    %offs = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %mask = arith.cmpi slt, %offs, %c3 : tensor<4xi32>
    %bp = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %ptrs = tt.addptr %bp, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x = tt.load %ptrs, %mask, %ninf : tensor<4x!tt.ptr<f32>>
    %val = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maxnumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<4xf32>) -> f32
    %sval = tt.splat %val : f32 -> tensor<4xf32>
    %eq_val = arith.cmpf oeq, %x, %sval : tensor<4xf32>
    %val_ok = arith.cmpf oeq, %val, %val : f32
    %x_nan = arith.cmpf une, %x, %x : tensor<4xf32>
    %sv_ok = tt.splat %val_ok : i1 -> tensor<4xi1>
    %matches = arith.select %sv_ok, %eq_val, %x_nan : tensor<4xi1>, tensor<4xi1>
    %cands = arith.select %matches, %offs, %inf_idx : tensor<4xi1>, tensor<4xi32>
    %idx = "tt.reduce"(%cands) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %m = arith.minsi %a, %b : i32
      tt.reduce.return %m : i32
    }) : (tensor<4xi32>) -> i32
    tt.store %val_ptr, %val : !tt.ptr<f32>
    tt.store %idx_ptr, %idx : !tt.ptr<i32>
    tt.return
  }
}
