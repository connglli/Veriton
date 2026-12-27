// RUN: not %veriton-eval --arg=0=5 %s | grep -q "CONFIRMED_VAL"
module {
  tt.func public @src(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.addi %x, %c1 : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%x: i32) -> i32 {
    %c2 = arith.constant 2 : i32
    %r = arith.addi %x, %c2 : i32
    tt.return %r : i32
  }
}
