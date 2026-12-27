// Ported from Alive2: alive-tv/bugs/pr31808.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%s_ptr: !tt.ptr<i64>, %s_len: !tt.ptr<i32>) -> i1 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %base_i64 = tt.load %s_ptr : !tt.ptr<i64>
    %base_i8 = tt.int_to_ptr %base_i64 : i64 -> !tt.ptr<i8>
    %base_p64 = tt.int_to_ptr %base_i64 : i64 -> !tt.ptr<i64>
    %len = tt.load %s_len : !tt.ptr<i32>
    %len64 = arith.extui %len : i32 to i64
    %byte_off = arith.shli %len64, %c3 overflow<nsw, nuw> : i64
    %p10 = tt.addptr %base_i8, %byte_off : !tt.ptr<i8>, i64
    %p13 = tt.addptr %base_p64, %c1 : !tt.ptr<i64>, i64
    %a10 = tt.ptr_to_int %p10 : !tt.ptr<i8> -> i64
    %a13 = tt.ptr_to_int %p13 : !tt.ptr<i64> -> i64
    %eq = arith.cmpi eq, %a13, %a10 : i64
    tt.return %eq : i1
  }
  tt.func public @tgt(%s_ptr: !tt.ptr<i64>, %s_len: !tt.ptr<i32>) -> i1 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %false = arith.constant false
    %base_i64 = tt.load %s_ptr : !tt.ptr<i64>
    %base_i8 = tt.int_to_ptr %base_i64 : i64 -> !tt.ptr<i8>
    %base_p64 = tt.int_to_ptr %base_i64 : i64 -> !tt.ptr<i64>
    %len = tt.load %s_len : !tt.ptr<i32>
    %len64 = arith.extui %len : i32 to i64
    %byte_off = arith.shli %len64, %c3 overflow<nsw, nuw> : i64
    %p9 = tt.addptr %base_i8, %byte_off : !tt.ptr<i8>, i64
    %p11 = tt.addptr %base_p64, %c1 : !tt.ptr<i64>, i64
    tt.return %false : i1
  }
}
