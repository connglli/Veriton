// Ported from Alive2: alive-tv/sub-is-not.srctgt.ll
// ERROR: Value mismatch
// CHECK-NOT: Transformation seems to be correct!
module {
  tt.func public @f1(%x: i8) -> i8 {
    %cm1 = arith.constant -1 : i8
    %m = arith.subi %x, %cm1 : i8
    tt.return %m : i8
  }
  tt.func public @f2(%x: i8) -> i8 {
    %c0 = arith.constant 0 : i8
    %m = arith.subi %c0, %x : i8
    tt.return %m : i8
  }
}
