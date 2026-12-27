// Ported from Alive2: unit/ctpop.opt
module {
  tt.func @const32() -> i8 {
    %c = arith.constant 32 : i8
    %r = math.ctpop %c : i8
    tt.return %r : i8
  }

  tt.func @var_shl() -> i8 {
    %c255 = arith.constant -1 : i8
    %c3 = arith.constant 3 : i8
    %a = arith.shli %c255, %c3 : i8
    %r = math.ctpop %a : i8
    tt.return %r : i8
  }

  tt.func @zero() -> i8 {
    %c = arith.constant 0 : i8
    %r = math.ctpop %c : i8
    tt.return %r : i8
  }

  tt.func @all_ones() -> i8 {
    %c = arith.constant -1 : i8
    %r = math.ctpop %c : i8
    tt.return %r : i8
  }

  tt.func @icmp_sle(%x: i8) -> i1 {
    %c2 = arith.constant 2 : i8
    %c6 = arith.constant 6 : i8
    %a = arith.shli %x, %c2 : i8
    %b = math.ctpop %a : i8
    %r = arith.cmpi sle, %b, %c6 : i8
    tt.return %r : i1
  }

  tt.func @icmp_sgt_false(%x: i8) -> i1 {
    %c3 = arith.constant 3 : i8
    %c5 = arith.constant 5 : i8
    %a = arith.shli %x, %c3 : i8
    %b = math.ctpop %a : i8
    %r = arith.cmpi sgt, %b, %c5 : i8
    tt.return %r : i1
  }
}
