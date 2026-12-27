// Sound: trunc(extsi(x)) == x.
module {
  tt.func public @src(%x: i8) -> i8 {
    %e = arith.extsi %x : i8 to i32
    %t = arith.trunci %e : i32 to i8
    tt.return %t : i8
  }
  tt.func public @tgt(%x: i8) -> i8 {
    tt.return %x : i8
  }
}
