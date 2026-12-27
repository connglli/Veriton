// Ported from Alive2: alive-tv/bitcast/cast-vec-roundtrip.srctgt.ll
// TEST-ARGS: --allow-poison-input
// Adapted to Triton's same-shape tensor bitcast rule (tensor<4xi32> <-> tensor<4xf32>).
module {
  tt.func public @src(%v: tensor<4xi32>) -> tensor<4xi32> {
    %t = tt.bitcast %v : tensor<4xi32> -> tensor<4xf32>
    %v2 = tt.bitcast %t : tensor<4xf32> -> tensor<4xi32>
    tt.return %v2 : tensor<4xi32>
  }
  tt.func public @tgt(%v: tensor<4xi32>) -> tensor<4xi32> {
    tt.return %v : tensor<4xi32>
  }
}
