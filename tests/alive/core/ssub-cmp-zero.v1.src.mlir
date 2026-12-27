// Ported from Alive2: alive-tv/ssub-cmp-zero.v1.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @f_sge(%x: i8, %y: i8) -> i1 {
    %ex = arith.extsi %x : i8 to i16
    %ey = arith.extsi %y : i8 to i16
    %diff = arith.subi %ex, %ey : i16
    %cmin = arith.constant -128 : i16
    %cmax = arith.constant 127 : i16
    %cl1 = arith.maxsi %diff, %cmin : i16
    %cl2 = arith.minsi %cl1, %cmax : i16
    %m = arith.trunci %cl2 : i16 to i8
    %c0 = arith.constant 0 : i8
    %r = arith.cmpi sge, %m, %c0 : i8
    tt.return %r : i1
  }
  tt.func public @f_sgt(%x: i8, %y: i8) -> i1 {
    %ex = arith.extsi %x : i8 to i16
    %ey = arith.extsi %y : i8 to i16
    %diff = arith.subi %ex, %ey : i16
    %cmin = arith.constant -128 : i16
    %cmax = arith.constant 127 : i16
    %cl1 = arith.maxsi %diff, %cmin : i16
    %cl2 = arith.minsi %cl1, %cmax : i16
    %m = arith.trunci %cl2 : i16 to i8
    %c0 = arith.constant 0 : i8
    %r = arith.cmpi sgt, %m, %c0 : i8
    tt.return %r : i1
  }
}
