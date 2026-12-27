// Sound: arith.select does not propagate poison from the unselected arm.
module {
  tt.func public @src(%x: i32) -> i32 {
    %t = arith.constant true
    %p = ub.poison : i32
    %r = arith.select %t, %x, %p : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%x: i32) -> i32 {
    tt.return %x : i32
  }
}
