// Ported from Alive2: unit/fp/fcmp.opt
module {
  tt.func @t0() -> i1 {
    %a = arith.constant 4.0 : f32
    %b = arith.constant 5.0 : f32
    %r = arith.cmpf oeq, %a, %b : f32
    tt.return %r : i1
  }

  tt.func @t1() -> i1 {
    %a = arith.constant 4.0 : f32
    %b = arith.constant 5.0 : f32
    %r = arith.cmpf one, %a, %b : f32
    tt.return %r : i1
  }

  tt.func @t2() -> i1 {
    %a = arith.constant 4.0 : f32
    %b = arith.constant 5.0 : f32
    %r = arith.cmpf olt, %a, %b : f32
    tt.return %r : i1
  }

  tt.func @t3() -> i1 {
    %a = arith.constant 1.0 : f32
    %b = arith.constant 2.0 : f32
    %r = arith.cmpf ueq, %a, %b : f32
    tt.return %r : i1
  }

  tt.func @t4() -> i1 {
    %a = arith.constant 1.0 : f32
    %b = arith.constant 2.0 : f32
    %r = arith.cmpf true, %a, %b : f32
    tt.return %r : i1
  }

  tt.func @t5() -> i1 {
    %a = arith.constant 4.0 : f32
    %b = arith.constant 5.0 : f32
    %r = arith.cmpf false, %a, %b : f32
    tt.return %r : i1
  }

  tt.func @t6() -> i1 {
    %a = arith.constant 4.0 : f32
    %b = arith.constant 4.0 : f32
    %r = arith.cmpf ole, %a, %b : f32
    tt.return %r : i1
  }

  tt.func @t7() -> i1 {
    %a = arith.constant 5.0 : f32
    %b = arith.constant 4.0 : f32
    %r = arith.cmpf oge, %a, %b : f32
    tt.return %r : i1
  }

  tt.func @t8() -> i1 {
    %a = arith.constant 1.0 : f32
    %b = arith.constant 2.0 : f32
    %r = arith.cmpf ord, %a, %b : f32
    tt.return %r : i1
  }

  tt.func @t9() -> i1 {
    %a = arith.constant 1.0 : f32
    %b = arith.constant 2.0 : f32
    %r = arith.cmpf uno, %a, %b : f32
    tt.return %r : i1
  }
}
