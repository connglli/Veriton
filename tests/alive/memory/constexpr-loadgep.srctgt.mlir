// Ported from Alive2: alive-tv/constexpr/loadgep.src.ll
module {
  tt.func public @src(%g: !tt.ptr<i16>) -> i8 {
    %z16 = arith.constant 0 : i16
    tt.store %g, %z16 : !tt.ptr<i16>
    %g8 = tt.bitcast %g : !tt.ptr<i16> -> !tt.ptr<i8>
    %c1 = arith.constant 1 : i64
    %p1 = tt.addptr %g8, %c1 : !tt.ptr<i8>, i64
    %x = tt.load %p1 : !tt.ptr<i8>
    tt.return %x : i8
  }
  tt.func public @tgt(%g: !tt.ptr<i16>) -> i8 {
    %z16 = arith.constant 0 : i16
    tt.store %g, %z16 : !tt.ptr<i16>
    %g8 = tt.bitcast %g : !tt.ptr<i16> -> !tt.ptr<i8>
    %c1 = arith.constant 1 : i64
    %p1 = tt.addptr %g8, %c1 : !tt.ptr<i8>, i64
    %x = tt.load %p1 : !tt.ptr<i8>
    %z8 = arith.constant 0 : i8
    tt.return %z8 : i8
  }
}
