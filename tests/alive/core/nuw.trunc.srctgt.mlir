// Ported from Alive2: alive-tv/nuw.trunc.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%x: i8) -> i8 {
    %trunc = arith.trunci %x overflow<nuw> : i8 to i1
    %zext = arith.extui %trunc : i1 to i8
    tt.return %zext : i8
  }
  tt.func public @tgt(%x: i8) -> i8 {
    tt.return %x : i8
  }
}
