// Upstream Triton regression: python/test/unit/language/test_standard.py (issue #11406)
// tl.softmax(x, dim=1) must normalize along axis 1; lowering along axis 0 miscompiles.
// TEST-ARGS: --concrete-precheck
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %mx = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maxnumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<2x2xf32>) -> tensor<2xf32>
    %mxe = tt.expand_dims %mx {axis = 1 : i32} : tensor<2xf32> -> tensor<2x1xf32>
    %mxb = tt.broadcast %mxe : tensor<2x1xf32> -> tensor<2x2xf32>
    %shifted = arith.subf %x, %mxb : tensor<2x2xf32>
    %num = math.exp %shifted : tensor<2x2xf32>
    %den = "tt.reduce"(%num) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<2x2xf32>) -> tensor<2xf32>
    %dene = tt.expand_dims %den {axis = 1 : i32} : tensor<2xf32> -> tensor<2x1xf32>
    %denb = tt.broadcast %dene : tensor<2x1xf32> -> tensor<2x2xf32>
    %out = arith.divf %num, %denb : tensor<2x2xf32>
    tt.return %out : tensor<2x2xf32>
  }

  tt.func public @tgt(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %mx = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maxnumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<2x2xf32>) -> tensor<2xf32>
    %mxe = tt.expand_dims %mx {axis = 0 : i32} : tensor<2xf32> -> tensor<1x2xf32>
    %mxb = tt.broadcast %mxe : tensor<1x2xf32> -> tensor<2x2xf32>
    %shifted = arith.subf %x, %mxb : tensor<2x2xf32>
    %num = math.exp %shifted : tensor<2x2xf32>
    %den = "tt.reduce"(%num) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<2x2xf32>) -> tensor<2xf32>
    %dene = tt.expand_dims %den {axis = 0 : i32} : tensor<2xf32> -> tensor<1x2xf32>
    %denb = tt.broadcast %dene : tensor<1x2xf32> -> tensor<2x2xf32>
    %out = arith.divf %num, %denb : tensor<2x2xf32>
    tt.return %out : tensor<2x2xf32>
  }
}
