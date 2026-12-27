// Ported from Alive2: alive-tv/wide-int-ucmp.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%x: i8) -> i2048 {
    %lt = arith.cmpi ult, %x, %x : i8
    %gt = arith.cmpi ugt, %x, %x : i8
    %cm1 = arith.constant -1 : i2048
    %c0 = arith.constant 0 : i2048
    %c1 = arith.constant 1 : i2048
    %s1 = arith.select %gt, %c1, %c0 : i2048
    %r = arith.select %lt, %cm1, %s1 : i2048
    tt.return %r : i2048
  }
  tt.func public @tgt(%x: i8) -> i2048 {
    %c0 = arith.constant 0 : i2048
    tt.return %c0 : i2048
  }
}
