// Ported from Alive2: alive-tv/ptrcmp/slt.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%ptr: !tt.ptr<i8>) -> i1 {
    %c0 = arith.constant 0 : i32
    %c42 = arith.constant 42 : i32
    %first1 = tt.addptr %ptr, %c0 : !tt.ptr<i8>, i32
    %last1 = tt.addptr %ptr, %c42 : !tt.ptr<i8>, i32
    %f = tt.ptr_to_int %first1 : !tt.ptr<i8> -> i64
    %l = tt.ptr_to_int %last1 : !tt.ptr<i8> -> i64
    %cmp = arith.cmpi slt, %f, %l : i64
    tt.return %cmp : i1
  }
  tt.func public @tgt(%ptr: !tt.ptr<i8>) -> i1 {
    %c0 = arith.constant 0 : i32
    %c42 = arith.constant 42 : i32
    %first1 = tt.addptr %ptr, %c0 : !tt.ptr<i8>, i32
    %last1 = tt.addptr %ptr, %c42 : !tt.ptr<i8>, i32
    %f = tt.ptr_to_int %first1 : !tt.ptr<i8> -> i64
    %l = tt.ptr_to_int %last1 : !tt.ptr<i8> -> i64
    %cmp = arith.cmpi slt, %f, %l : i64
    tt.return %cmp : i1
  }
}
