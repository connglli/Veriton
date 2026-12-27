// Ported from Alive2: alive-tv/ffs-3.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src() -> i32 {
    %x = arith.constant 10 : i32
    %z = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %is0 = arith.cmpi eq, %x, %z : i32
    %tz = math.cttz %x : i32
    %p1 = arith.addi %tz, %c1 : i32
    %r = arith.select %is0, %z, %p1 : i32
    tt.return %r : i32
  }
  tt.func public @tgt() -> i32 {
    %c3 = arith.constant 3 : i32
    tt.return %c3 : i32
  }
}
