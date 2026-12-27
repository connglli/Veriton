// Ported from Alive2: alive-tv/phi.src.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @f(%n: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %cmp = arith.cmpi eq, %n, %c0 : i32
    cf.cond_br %cmp, ^end(%c0 : i32), ^loop(%c0, %c0 : i32, i32)
  ^loop(%i: i32, %r: i32):
    %i2 = arith.addi %i, %c1 : i32
    %r2 = arith.addi %r, %c2 : i32
    %c = arith.cmpi eq, %i2, %n : i32
    cf.cond_br %c, ^end(%r2 : i32), ^loop(%i2, %r2 : i32, i32)
  ^end(%ret: i32):
    tt.return %ret : i32
  }
  tt.func public @f2(%n: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %cmp = arith.cmpi eq, %n, %c0 : i32
    cf.cond_br %cmp, ^end(%c0 : i32), ^loop(%c0, %c0 : i32, i32)
  ^loop(%i: i32, %r: i32):
    %i2 = arith.addi %i, %c1 : i32
    %r2 = arith.addi %r, %c2 : i32
    %c = arith.cmpi eq, %i2, %n : i32
    cf.cond_br %c, ^end(%r2 : i32), ^loop(%i2, %r2 : i32, i32)
  ^end(%ret: i32):
    tt.return %ret : i32
  }
}
