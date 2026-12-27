// Ported from Alive2: alive-tv/sub-is-not.srctgt.ll
module {
  tt.func public @f1(%x: i8) -> i8 {
    %cm1 = arith.constant -1 : i8
    %m = arith.xori %x, %cm1 : i8
    tt.return %m : i8
  }
  tt.func public @f2(%x: i8) -> i8 {
    %cm1 = arith.constant -1 : i8
    %m = arith.xori %x, %cm1 : i8
    tt.return %m : i8
  }
}
