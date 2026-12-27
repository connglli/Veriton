// Ported from Alive2: alive-tv/ptrcmp/gep-zero.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%glb: !tt.ptr<i8>, %idx: i64) -> i1 {
    %p = tt.addptr %glb, %idx : !tt.ptr<i8>, i64
    %pi = tt.ptr_to_int %p : !tt.ptr<i8> -> i64
    %c0 = arith.constant 0 : i64
    %c = arith.cmpi eq, %pi, %c0 : i64
    tt.return %c : i1
  }
  tt.func public @tgt(%glb: !tt.ptr<i8>, %idx: i64) -> i1 {
    %f = arith.constant false
    tt.return %f : i1
  }
}
