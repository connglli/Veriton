// RUN: not %veriton-exec --check-poison %s | grep -q "Return poison: reachable"
// RUN: %veriton-exec --arg=1=3 --check-poison %s | grep -q "Return poison: unreachable"
module {
  tt.func public @shl(%x: i32, %s: i32) -> i32 {
    %r = arith.shli %x, %s : i32
    tt.return %r : i32
  }
}
