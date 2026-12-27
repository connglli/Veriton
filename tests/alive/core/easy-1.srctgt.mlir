// Ported from Alive2: alive-tv/easy-1.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%a: i8, %b: i8) -> i8 {
    %x = arith.addi %a, %b overflow<nsw> : i8
    tt.return %x : i8
  }
  tt.func public @tgt(%a: i8, %b: i8) -> i8 {
    %x = arith.addi %a, %b : i8
    tt.return %x : i8
  }
}
