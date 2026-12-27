// Ported from Alive2: alive-tv/bugs/pr49495.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%a: !tt.ptr<i8>, %b: !tt.ptr<i8>) -> i1 {
    %cm1 = arith.constant -1 : i64
    %false = arith.constant false
    %ai = tt.ptr_to_int %a : !tt.ptr<i8> -> i64
    %bi = tt.ptr_to_int %b : !tt.ptr<i8> -> i64
    %cond1 = arith.cmpi ne, %ai, %bi : i64
    %a2 = tt.addptr %a, %cm1 : !tt.ptr<i8>, i64
    %a2i = tt.ptr_to_int %a2 : !tt.ptr<i8> -> i64
    %cond2 = arith.cmpi ugt, %a2i, %bi : i64
    %res = arith.select %cond1, %cond2, %false : i1
    tt.return %res : i1
  }
  tt.func public @tgt(%a: !tt.ptr<i8>, %b: !tt.ptr<i8>) -> i1 {
    %cm1 = arith.constant -1 : i64
    %bi = tt.ptr_to_int %b : !tt.ptr<i8> -> i64
    %a2 = tt.addptr %a, %cm1 : !tt.ptr<i8>, i64
    %a2i = tt.ptr_to_int %a2 : !tt.ptr<i8> -> i64
    %cond2 = arith.cmpi ugt, %a2i, %bi : i64
    tt.return %cond2 : i1
  }
}
