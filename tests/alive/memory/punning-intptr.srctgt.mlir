// Ported from Alive2: alive-tv/memory/punning-intptr.srctgt.ll
module {
  tt.func public @src(%ptr: !tt.ptr<i64>) -> i64 {
    %raw = tt.load %ptr : !tt.ptr<i64>
    %p = tt.int_to_ptr %raw : i64 -> !tt.ptr<i8>
    %r = tt.ptr_to_int %p : !tt.ptr<i8> -> i64
    tt.return %r : i64
  }
  tt.func public @tgt(%ptr: !tt.ptr<i64>) -> i64 {
    %v = tt.load %ptr : !tt.ptr<i64>
    tt.return %v : i64
  }
}
