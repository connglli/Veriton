// Ported from Alive2: alive-tv/refinement/null-glb-fail.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%p: !tt.ptr<i8>, %glb: !tt.ptr<i8>) -> !tt.ptr<i8> {
    %pi = tt.ptr_to_int %p : !tt.ptr<i8> -> i64
    %c0 = arith.constant 0 : i64
    %c = arith.cmpi eq, %pi, %c0 : i64
    cf.cond_br %c, ^if_then, ^if_end
  ^if_then:
    tt.return %p : !tt.ptr<i8>
  ^if_end:
    tt.return %glb : !tt.ptr<i8>
  }
  tt.func public @tgt(%p: !tt.ptr<i8>, %glb: !tt.ptr<i8>) -> !tt.ptr<i8> {
    tt.return %glb : !tt.ptr<i8>
  }
}
