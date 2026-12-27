// Ported from Alive2: alive-tv/attrs/dereferenceable-increase.srctgt.ll
// ERROR: Source is more defined than target
// Strengthening dereferenceable(4) to dereferenceable(8) introduces OOB read UB on bytes 4..7.
module {
  tt.func public @src(%p: !tt.ptr<i32>) -> i32 {
    %_d4 = tt.load %p : !tt.ptr<i32>
    %z = arith.constant 0 : i32
    tt.return %z : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>) -> i32 {
    %p64 = tt.bitcast %p : !tt.ptr<i32> -> !tt.ptr<i64>
    %_d8 = tt.load %p64 : !tt.ptr<i64>
    %z = arith.constant 0 : i32
    tt.return %z : i32
  }
}
