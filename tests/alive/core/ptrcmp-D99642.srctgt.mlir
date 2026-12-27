// Ported from Alive2: alive-tv/ptrcmp/D99642.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%a: !tt.ptr<i64>) -> i1 {
    %c0 = arith.constant 0 : i64
    tt.store %a, %c0 : !tt.ptr<i64>
    %i = tt.ptr_to_int %a : !tt.ptr<i64> -> i64
    %neg = arith.subi %c0, %i : i64
    %a8 = tt.bitcast %a : !tt.ptr<i64> -> !tt.ptr<i8>
    %q = tt.addptr %a8, %neg : !tt.ptr<i8>, i64
    %qi = tt.ptr_to_int %q : !tt.ptr<i8> -> i64
    %c = arith.cmpi eq, %qi, %c0 : i64
    tt.return %c : i1
  }
  tt.func public @tgt(%a: !tt.ptr<i64>) -> i1 {
    %c0 = arith.constant 0 : i64
    tt.store %a, %c0 : !tt.ptr<i64>
    %f = arith.constant false
    tt.return %f : i1
  }
}
