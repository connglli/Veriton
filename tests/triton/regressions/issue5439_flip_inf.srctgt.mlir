// Upstream Triton regression: python/test/unit/language/test_standard.py (issue #5439)
// Flipping pairs via XOR preserves +inf; arithmetic (sum - x) turns [a, +inf] into [+inf, NaN].
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %xi = tt.bitcast %x : tensor<2x2xf32> -> tensor<2x2xi32>
    %xr = "tt.reduce"(%xi) <{axis = 1 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %c = arith.xori %a, %b : i32
      tt.reduce.return %c : i32
    }) : (tensor<2x2xi32>) -> tensor<2xi32>
    %xe = tt.expand_dims %xr {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %xb = tt.broadcast %xe : tensor<2x1xi32> -> tensor<2x2xi32>
    %flipped = arith.xori %xi, %xb : tensor<2x2xi32>
    %out = tt.bitcast %flipped : tensor<2x2xi32> -> tensor<2x2xf32>
    tt.return %out : tensor<2x2xf32>
  }

  tt.func public @tgt(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %sr = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %c = arith.addf %a, %b : f32
      tt.reduce.return %c : f32
    }) : (tensor<2x2xf32>) -> tensor<2xf32>
    %se = tt.expand_dims %sr {axis = 1 : i32} : tensor<2xf32> -> tensor<2x1xf32>
    %sb = tt.broadcast %se : tensor<2x1xf32> -> tensor<2x2xf32>
    %out = arith.subf %sb, %x : tensor<2x2xf32>
    tt.return %out : tensor<2x2xf32>
  }
}
