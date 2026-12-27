// Ported from Alive2: alive-tv/ffsll-2.srctgt.ll
module {
  tt.func public @src() -> i32 {
    %c0 = arith.constant 0 : i32
    tt.return %c0 : i32
  }
  tt.func public @tgt() -> i32 {
    %x = arith.constant 0 : i64
    %z = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %is0 = arith.cmpi eq, %x, %z : i64
    %tz = math.cttz %x : i64
    %p1 = arith.addi %tz, %c1 : i64
    %r = arith.select %is0, %z, %p1 : i64
    %v = arith.trunci %r : i64 to i32
    tt.return %v : i32
  }
}
