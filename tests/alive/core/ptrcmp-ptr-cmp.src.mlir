// Ported from Alive2: alive-tv/ptrcmp/ptr-cmp.src.ll
module {
  tt.func public @f(%a: !tt.ptr<i64>) -> i1 {
    %load = tt.load %a : !tt.ptr<i64>
    %p = tt.int_to_ptr %load : i64 -> !tt.ptr<i8>
    %integral = tt.ptr_to_int %p : !tt.ptr<i8> -> i64
    %c0 = arith.constant 0 : i64
    %cmp = arith.cmpi slt, %integral, %c0 : i64
    tt.return %cmp : i1
  }
}
