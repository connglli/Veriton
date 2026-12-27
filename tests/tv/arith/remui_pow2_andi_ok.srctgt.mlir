// Sound: unsigned remainder by 8 equals bitwise AND with 7.
module {
  tt.func public @src(%x: i32) -> i32 {
    %c8 = arith.constant 8 : i32
    %r = arith.remui %x, %c8 : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%x: i32) -> i32 {
    %c7 = arith.constant 7 : i32
    %r = arith.andi %x, %c7 : i32
    tt.return %r : i32
  }
}
