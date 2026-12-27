// Sound: tt.divisibility = 16 guarantees low 4 bits are zero and refines tt.divisibility = 8.
module {
  tt.func public @src(%x: i64 {tt.divisibility = 16 : i32}) -> i64 {
    %mask = arith.constant 15 : i64
    %r = arith.andi %x, %mask : i64
    tt.return %r : i64
  }
  tt.func public @tgt(%x: i64 {tt.divisibility = 8 : i32}) -> i64 {
    %c0 = arith.constant 0 : i64
    tt.return %c0 : i64
  }
}
