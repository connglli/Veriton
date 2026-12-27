// Ported from Alive2: alive-tv/fp/fneg.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%x: f16, %y: f16) -> f16 {
    %nz = arith.constant -0.000000e+00 : f16
    %s = arith.subf %nz, %x : f16
    tt.return %s : f16
  }
  tt.func public @tgt(%x: f16, %y: f16) -> f16 {
    %s = arith.negf %x : f16
    tt.return %s : f16
  }
}
