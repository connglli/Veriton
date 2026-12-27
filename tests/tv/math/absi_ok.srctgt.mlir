// Sound: math.absi(x) == select(x < 0, -x, x) (including INT_MIN wrap).
module {
  tt.func public @src(%x: i16) -> i16 {
    %r = math.absi %x : i16
    tt.return %r : i16
  }
  tt.func public @tgt(%x: i16) -> i16 {
    %c0 = arith.constant 0 : i16
    %neg = arith.subi %c0, %x : i16
    %lt = arith.cmpi slt, %x, %c0 : i16
    %r = arith.select %lt, %neg, %x : i16
    tt.return %r : i16
  }
}
