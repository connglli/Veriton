// Verify tt.clmul is distinguished from standard integer multiplication.
// RUN: not %veriton-tv %s | grep -q "Value mismatch"
module {
  tt.func @src(%x: i32, %y: i32) -> i32 {
    %r = tt.clmul %x, %y : i32
    tt.return %r : i32
  }

  tt.func @tgt(%x: i32, %y: i32) -> i32 {
    %r = arith.muli %x, %y : i32
    tt.return %r : i32
  }
}
