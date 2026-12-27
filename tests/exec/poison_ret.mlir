// RUN: not %veriton-exec --check-poison %s | grep -q "Return poison: reachable"
// RUN: %veriton-exec --arg=0=10 --check-poison %s | grep -q "Return poison: unreachable"
module {
  tt.func public @poison_ret(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.addi %x, %c1 overflow<nsw> : i32
    tt.return %r : i32
  }
}
