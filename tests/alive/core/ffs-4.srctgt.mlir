// Ported from Alive2: alive-tv/ffs-4.srctgt.ll
module {
  tt.func public @src() -> i32 {
    %x = arith.constant -2147483648 : i32
    %z = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %is0 = arith.cmpi eq, %x, %z : i32
    %tz = math.cttz %x : i32
    %p1 = arith.addi %tz, %c1 : i32
    %r = arith.select %is0, %z, %p1 : i32
    tt.return %r : i32
  }
  tt.func public @tgt() -> i32 {
    %c32 = arith.constant 32 : i32
    tt.return %c32 : i32
  }
}
