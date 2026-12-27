// Ported from Alive2: alive-tv/memory/glb-arg-noalias-fail-2.src.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%pptr: !tt.ptr<i64>, %glb: !tt.ptr<i8>) -> i8 {
    %raw = tt.load %pptr : !tt.ptr<i64>
    %ptr = tt.int_to_ptr %raw : i64 -> !tt.ptr<i8>
    %c10 = arith.constant 10 : i8
    %c20 = arith.constant 20 : i8
    tt.store %ptr, %c10 : !tt.ptr<i8>
    tt.store %glb, %c20 : !tt.ptr<i8>
    %v = tt.load %ptr : !tt.ptr<i8>
    tt.return %v : i8
  }
  tt.func public @tgt(%pptr: !tt.ptr<i64>, %glb: !tt.ptr<i8>) -> i8 {
    %raw = tt.load %pptr : !tt.ptr<i64>
    %ptr = tt.int_to_ptr %raw : i64 -> !tt.ptr<i8>
    %c10 = arith.constant 10 : i8
    %c20 = arith.constant 20 : i8
    tt.store %ptr, %c10 : !tt.ptr<i8>
    tt.store %glb, %c20 : !tt.ptr<i8>
    tt.return %c10 : i8
  }
}
