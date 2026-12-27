// Ported from Alive2: alive-tv/bitcast/vec-cast-roundtrip.srctgt.ll
// TEST-ARGS: --allow-poison-input
// Adapted to Triton's same-shape tensor bitcast rule (tensor<4xf16> <-> tensor<4xi16>).
module {
  tt.func public @src(%t: tensor<4xf16>) -> tensor<4xf16> {
    %v = tt.bitcast %t : tensor<4xf16> -> tensor<4xi16>
    %t2 = tt.bitcast %v : tensor<4xi16> -> tensor<4xf16>
    tt.return %t2 : tensor<4xf16>
  }
  tt.func public @tgt(%t: tensor<4xf16>) -> tensor<4xf16> {
    tt.return %t : tensor<4xf16>
  }
}
