// Ported from Alive2: alive-tv/wide-int-constant.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%x: i2048) -> i2048 {
    %c1 = arith.constant 1 : i2048
    %r = arith.addi %x, %c1 : i2048
    tt.return %r : i2048
  }
  tt.func public @tgt(%x: i2048) -> i2048 {
    %cm1 = arith.constant -1 : i2048
    %r = arith.subi %x, %cm1 : i2048
    tt.return %r : i2048
  }
}
