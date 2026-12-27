// Ported from Alive2: alive-tv/constexpr/phigep-fail.src.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%g: !tt.ptr<i16>, %cond: i1) -> i8 {
    %v1 = arith.constant 1 : i16
    tt.store %g, %v1 : !tt.ptr<i16>
    %full = tt.load %g : !tt.ptr<i16>
    %g8 = tt.bitcast %g : !tt.ptr<i16> -> !tt.ptr<i8>
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %a0 = tt.addptr %g8, %c0 : !tt.ptr<i8>, i64
    %a1 = tt.addptr %g8, %c1 : !tt.ptr<i8>, i64
    cf.cond_br %cond, ^A, ^B
  ^A:
    cf.br ^EXIT(%a0 : !tt.ptr<i8>)
  ^B:
    cf.br ^EXIT(%a1 : !tt.ptr<i8>)
  ^EXIT(%addr: !tt.ptr<i8>):
    %x = tt.load %addr : !tt.ptr<i8>
    tt.return %x : i8
  }
  tt.func public @tgt(%g: !tt.ptr<i16>, %cond: i1) -> i8 {
    %v1 = arith.constant 1 : i16
    tt.store %g, %v1 : !tt.ptr<i16>
    %g8 = tt.bitcast %g : !tt.ptr<i16> -> !tt.ptr<i8>
    cf.cond_br %cond, ^A, ^B
  ^A:
    %c1 = arith.constant 1 : i64
    %a1 = tt.addptr %g8, %c1 : !tt.ptr<i8>, i64
    cf.br ^EXIT(%a1 : !tt.ptr<i8>)
  ^B:
    %c0 = arith.constant 0 : i64
    %a2 = tt.addptr %g8, %c0 : !tt.ptr<i8>, i64
    cf.br ^EXIT(%a2 : !tt.ptr<i8>)
  ^EXIT(%addr: !tt.ptr<i8>):
    %x = tt.load %addr : !tt.ptr<i8>
    tt.return %x : i8
  }
}
