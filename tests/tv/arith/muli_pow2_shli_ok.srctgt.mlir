// Sound: x * 8 == x << 3.
module {
  tt.func public @src(%a: i32) -> i32 {
    %c8 = arith.constant 8 : i32
    %r = arith.muli %a, %c8 : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%a: i32) -> i32 {
    %c3 = arith.constant 3 : i32
    %r = arith.shli %a, %c3 : i32
    tt.return %r : i32
  }
}
