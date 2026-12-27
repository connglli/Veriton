// Ported from Alive2: alive-tv/constexpr/constgep-fail.src.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%x: !tt.ptr<i8>, %y: !tt.ptr<i64>) -> !tt.ptr<i8> {
    %c0 = arith.constant 0 : i64
    %x0 = tt.addptr %x, %c0 : !tt.ptr<i8>, i64
    %ix0 = tt.ptr_to_int %x0 : !tt.ptr<i8> -> i64
    tt.store %y, %ix0 : !tt.ptr<i64>
    %raw = tt.load %y : !tt.ptr<i64>
    %p = tt.int_to_ptr %raw : i64 -> !tt.ptr<i8>
    tt.return %p : !tt.ptr<i8>
  }
  tt.func public @tgt(%x: !tt.ptr<i8>, %y: !tt.ptr<i64>) -> !tt.ptr<i8> {
    %c0 = arith.constant 0 : i64
    %x0 = tt.addptr %x, %c0 : !tt.ptr<i8>, i64
    %ix0 = tt.ptr_to_int %x0 : !tt.ptr<i8> -> i64
    tt.store %y, %ix0 : !tt.ptr<i64>
    %raw = tt.load %y : !tt.ptr<i64>
    %c1 = arith.constant 1 : i64
    %b = tt.addptr %x, %c1 : !tt.ptr<i8>, i64
    tt.return %b : !tt.ptr<i8>
  }
}
