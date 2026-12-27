// Ported from Alive2: alive-tv/assume/assert.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%a: i16, %b: i16) {
    %c = arith.cmpi eq, %a, %b : i16
    tt.assert %c, "assert" : i1
    tt.return
  }
  tt.func public @tgt(%a: i16, %b: i16) {
    tt.return
  }
}
