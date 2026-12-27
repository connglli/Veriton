// Ported from Alive2: alive-tv/int2ptr/gep_cmp.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%p: !tt.ptr<i8>) -> i1 {
    %c1 = arith.constant 1 : i64
    %p2 = tt.addptr %p, %c1 : !tt.ptr<i8>, i64
    %i2 = tt.ptr_to_int %p2 : !tt.ptr<i8> -> i64
    %i0 = tt.ptr_to_int %p : !tt.ptr<i8> -> i64
    %r = arith.cmpi ult, %i2, %i0 : i64
    tt.return %r : i1
  }
  tt.func public @tgt(%p: !tt.ptr<i8>) -> i1 {
    %cm1 = arith.constant -1 : i64
    %ptr = tt.int_to_ptr %cm1 : i64 -> !tt.ptr<i8>
    %i0 = tt.ptr_to_int %p : !tt.ptr<i8> -> i64
    %im1 = tt.ptr_to_int %ptr : !tt.ptr<i8> -> i64
    %r = arith.cmpi eq, %i0, %im1 : i64
    tt.return %r : i1
  }
}
