// Sound: ceildivui(x, 1) == x.
module {
  tt.func public @src(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.ceildivui %x, %c1 : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%x: i32) -> i32 {
    tt.return %x : i32
  }
}
