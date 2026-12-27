// Ported from Alive2: alive-tv/non-ub-exploitation/ok.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%a: i8) -> i8 {
    tt.return %a : i8
  }
  tt.func public @tgt(%a: i8) -> i8 {
    tt.return %a : i8
  }
}
