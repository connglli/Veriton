// Ported from Alive2: alive-tv/nsw.trunc.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%x: i8) -> i8 {
    %trunc = arith.trunci %x overflow<nsw> : i8 to i1
    %sext = arith.extsi %trunc : i1 to i8
    tt.return %sext : i8
  }
  tt.func public @tgt(%x: i8) -> i8 {
    tt.return %x : i8
  }
}
