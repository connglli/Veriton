// Ported from Alive2: alive-tv/fp/D113543-fptosi.srctgt.ll
module {
  tt.func public @src() -> i16 {
    %c0 = arith.constant 0 : i16
    tt.return %c0 : i16
  }
  tt.func public @tgt() -> i16 {
    %c = arith.constant -2.500000e-01 : f16
    %a = arith.fptosi %c : f16 to i16
    tt.return %a : i16
  }
}
