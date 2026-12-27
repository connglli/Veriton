// Sound: unsigned division by 4 equals logical right shift by 2.
module {
  tt.func public @src(%x: i32) -> i32 {
    %c4 = arith.constant 4 : i32
    %r = arith.divui %x, %c4 : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%x: i32) -> i32 {
    %c2 = arith.constant 2 : i32
    %r = arith.shrui %x, %c2 : i32
    tt.return %r : i32
  }
}
