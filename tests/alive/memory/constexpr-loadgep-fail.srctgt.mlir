// Ported from Alive2: alive-tv/constexpr/loadgep-fail.src.ll
// ERROR: Value mismatch
// Little-endian i16 1 has byte 0 = 1 and byte 1 = 0.
module {
  tt.func public @src(%g: !tt.ptr<i16>) -> i8 {
    %v1 = arith.constant 1 : i16
    tt.store %g, %v1 : !tt.ptr<i16>
    %full = tt.load %g : !tt.ptr<i16>
    %g8 = tt.bitcast %g : !tt.ptr<i16> -> !tt.ptr<i8>
    %c1 = arith.constant 1 : i64
    %p1 = tt.addptr %g8, %c1 : !tt.ptr<i8>, i64
    %x = tt.load %p1 : !tt.ptr<i8>
    tt.return %x : i8
  }
  tt.func public @tgt(%g: !tt.ptr<i16>) -> i8 {
    %v1 = arith.constant 1 : i16
    tt.store %g, %v1 : !tt.ptr<i16>
    %g8 = tt.bitcast %g : !tt.ptr<i16> -> !tt.ptr<i8>
    %c0 = arith.constant 0 : i64
    %p0 = tt.addptr %g8, %c0 : !tt.ptr<i8>, i64
    %x = tt.load %p0 : !tt.ptr<i8>
    tt.return %x : i8
  }
}
