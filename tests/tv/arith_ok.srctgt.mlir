// Sound identity transformation: x + 0 == x
module {
  tt.func public @src(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %r = arith.addi %x, %c0 : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%x: i32) -> i32 {
    tt.return %x : i32
  }
}
