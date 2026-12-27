// Verify --check-axis-info respects CFG reachability conditions and handles
// wide i128 constants without truncating to 0.
// RUN: %veriton-tv --check-axis-info %s | grep -q "All checked AxisInfo facts are sound!"
module {
  tt.func @cfg_and_i128(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %big = arith.constant 18446744073709551617 : i128
    %lo = arith.trunci %big : i128 to i32
    %cmp = arith.cmpi eq, %x, %c0 : i32
    cf.cond_br %cmp, ^bb1, ^bb2
  ^bb1:
    %r1 = arith.addi %x, %lo : i32
    cf.br ^exit(%r1 : i32)
  ^bb2:
    %r2 = arith.addi %x, %c1 : i32
    cf.br ^exit(%r2 : i32)
  ^exit(%res: i32):
    tt.return %res : i32
  }
}
