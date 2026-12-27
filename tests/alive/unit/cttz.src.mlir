// Ported from Alive2: unit/cttz.opt
module {
  tt.func @const32() -> i8 {
    %c = arith.constant 32 : i8
    %r = math.cttz %c : i8
    tt.return %r : i8
  }

  tt.func @const0() -> i8 {
    %c = arith.constant 0 : i8
    %r = math.cttz %c : i8
    tt.return %r : i8
  }

  tt.func @var_shl() -> i8 {
    %c1 = arith.constant 1 : i8
    %c3 = arith.constant 3 : i8
    %k = arith.shli %c1, %c3 : i8
    %r = math.cttz %k : i8
    tt.return %r : i8
  }

  tt.func @var_shr() -> i8 {
    %c64 = arith.constant 64 : i8
    %c2 = arith.constant 2 : i8
    %k = arith.shrui %c64, %c2 : i8
    %r = math.cttz %k : i8
    tt.return %r : i8
  }

  tt.func @zero_i4() -> i4 {
    %c1 = arith.constant 1 : i4
    %r = math.cttz %c1 : i4
    tt.return %r : i4
  }

  tt.func @sge_1(%x: i4) -> i1 {
    %c1 = arith.constant 1 : i4
    %a = arith.shli %x, %c1 : i4
    %b = math.cttz %a : i4
    %r = arith.cmpi sge, %b, %c1 : i4
    tt.return %r : i1
  }
}
