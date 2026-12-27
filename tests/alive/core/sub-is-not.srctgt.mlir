// Ported from Alive2: alive-tv/sub-is-not.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%x: i8) -> i8 {
    %cm1 = arith.constant -1 : i8
    %m = arith.subi %cm1, %x : i8
    tt.return %m : i8
  }
  tt.func public @tgt(%x: i8) -> i8 {
    %cm1 = arith.constant -1 : i8
    %m = arith.xori %x, %cm1 : i8
    tt.return %m : i8
  }
}
