// Sound: non-power-of-two integer tt.divisibility = 6 uses signed divisibility,
// so signed remainder by 3 is zero (including negative multiples such as -6).
module {
  tt.func public @src(%x: i32 {tt.divisibility = 6 : i32}) -> i32 {
    %c3 = arith.constant 3 : i32
    %r = arith.remsi %x, %c3 : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%x: i32 {tt.divisibility = 6 : i32}) -> i32 {
    %c0 = arith.constant 0 : i32
    tt.return %c0 : i32
  }
}
