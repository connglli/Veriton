// Ported from Alive2: alive-tv/fp/D113543-fptoui.srctgt.ll
// Truncating -0.25 towards zero yields 0, which is in unsigned i16 range [0, 65535].
module {
  tt.func public @src() -> i16 {
    %c0 = arith.constant 0 : i16
    tt.return %c0 : i16
  }
  tt.func public @tgt() -> i16 {
    %c = arith.constant -2.500000e-01 : f16
    %a = arith.fptoui %c : f16 to i16
    tt.return %a : i16
  }
}
