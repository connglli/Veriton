// Ported from Alive2: alive-tv/memory/store-ptr-fail.src.ll
// ERROR: Mismatch in global memory
// Overlapping 8-byte stores at %ptr+1 and %ptr cannot be reordered.
module {
  tt.func public @src(%ptr: !tt.ptr<i8>) {
    %val = tt.ptr_to_int %ptr : !tt.ptr<i8> -> i64
    %c1 = arith.constant 1 : i64
    %ptr1 = tt.addptr %ptr, %c1 : !tt.ptr<i8>, i64
    %dst1 = tt.bitcast %ptr1 : !tt.ptr<i8> -> !tt.ptr<i64>
    tt.store %dst1, %val : !tt.ptr<i64>
    %dst0 = tt.bitcast %ptr : !tt.ptr<i8> -> !tt.ptr<i64>
    tt.store %dst0, %val : !tt.ptr<i64>
    tt.return
  }
  tt.func public @tgt(%ptr: !tt.ptr<i8>) {
    %val = tt.ptr_to_int %ptr : !tt.ptr<i8> -> i64
    %dst0 = tt.bitcast %ptr : !tt.ptr<i8> -> !tt.ptr<i64>
    tt.store %dst0, %val : !tt.ptr<i64>
    %c1 = arith.constant 1 : i64
    %ptr1 = tt.addptr %ptr, %c1 : !tt.ptr<i8>, i64
    %dst1 = tt.bitcast %ptr1 : !tt.ptr<i8> -> !tt.ptr<i64>
    tt.store %dst1, %val : !tt.ptr<i64>
    tt.return
  }
}
