// Ported from Alive2: alive-tv/attrs/null_is_valid2.srctgt.ll
// ERROR: Value mismatch
// %p may alias address 0 when null is valid.
module {
  tt.func public @src(%p: !tt.ptr<i8>) -> i8 {
    %c0 = arith.constant 0 : i64
    %null = tt.int_to_ptr %c0 : i64 -> !tt.ptr<i8>
    %c2 = arith.constant 2 : i8
    %c3 = arith.constant 3 : i8
    tt.store %null, %c2 : !tt.ptr<i8>
    tt.store %p, %c3 : !tt.ptr<i8>
    %v = tt.load %null : !tt.ptr<i8>
    tt.return %v : i8
  }
  tt.func public @tgt(%p: !tt.ptr<i8>) -> i8 {
    %c0 = arith.constant 0 : i64
    %null = tt.int_to_ptr %c0 : i64 -> !tt.ptr<i8>
    %c2 = arith.constant 2 : i8
    %c3 = arith.constant 3 : i8
    tt.store %null, %c2 : !tt.ptr<i8>
    tt.store %p, %c3 : !tt.ptr<i8>
    tt.return %c2 : i8
  }
}
