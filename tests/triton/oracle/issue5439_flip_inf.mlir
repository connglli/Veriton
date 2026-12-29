// Upstream Triton regression: python/test/unit/language/test_standard.py (issue #5439)
// 3-way check on [0..6, +inf]: GPU vs veriton-eval, GPU --diff vs buggy addf/subf flip, and veriton-tv.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:8 --arg=1=buf:f32:0.0,1.0,2.0,3.0,4.0,5.0,6.0,0x7f800000 %s | grep -q "ORACLE_MATCH"
// RUN: not %triton-exec --diff %s %S/issue5439_flip_inf.tgt.mlir --arg=0=buf:f32:8 --arg=1=buf:f32:0.0,1.0,2.0,3.0,4.0,5.0,6.0,0x7f800000 | grep -q "GPU_DIFF"
// RUN: not %veriton-tv --concrete-precheck %s %S/issue5439_flip_inf.tgt.mlir | grep -q "Mismatch in global memory"
module {
  tt.func public @k_flip_inf(%out_ptr: !tt.ptr<f32>, %x_ptr: !tt.ptr<f32>) {
    %offs = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %xbp = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %xptrs = tt.addptr %xbp, %offs : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %x = tt.load %xptrs : tensor<8x!tt.ptr<f32>>
    %y = tt.reshape %x : tensor<8xf32> -> tensor<4x2xf32>
    %yi = tt.bitcast %y : tensor<4x2xf32> -> tensor<4x2xi32>
    %xr = "tt.reduce"(%yi) <{axis = 1 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %c = arith.xori %a, %b : i32
      tt.reduce.return %c : i32
    }) : (tensor<4x2xi32>) -> tensor<4xi32>
    %xe = tt.expand_dims %xr {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %xb = tt.broadcast %xe : tensor<4x1xi32> -> tensor<4x2xi32>
    %xf = arith.xori %yi, %xb : tensor<4x2xi32>
    %yf = tt.bitcast %xf : tensor<4x2xi32> -> tensor<4x2xf32>
    %out = tt.reshape %yf : tensor<4x2xf32> -> tensor<8xf32>
    %obp = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %optrs = tt.addptr %obp, %offs : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    tt.store %optrs, %out : tensor<8x!tt.ptr<f32>>
    tt.return
  }
}
