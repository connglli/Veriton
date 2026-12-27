// RUN: %veriton-exec --check-ub --check-poison %s | grep -q "Status: UB-free"
module {
  tt.func public @safe(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.addi %x, %c1 : i32
    tt.return %r : i32
  }
}
