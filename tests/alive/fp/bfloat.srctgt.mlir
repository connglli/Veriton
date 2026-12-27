// Ported from Alive2: alive-tv/fp/bfloat.srctgt.ll
module {
  tt.func public @src() -> i16 {
    %c = arith.constant 3.000000e+00 : bf16
    %r = arith.bitcast %c : bf16 to i16
    tt.return %r : i16
  }
  tt.func public @tgt() -> i16 {
    %c = arith.constant 16448 : i16
    tt.return %c : i16
  }
}
