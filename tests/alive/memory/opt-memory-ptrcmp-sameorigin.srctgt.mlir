// Ported from Alive2: alive-tv/opt-memory/ptrcmp-sameorigin.ident.ll
module {
  tt.func public @src(%p: !tt.ptr<i8>) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %p2 = tt.addptr %p, %c0 : !tt.ptr<i8>, i64
    %p3 = tt.addptr %p, %c1 : !tt.ptr<i8>, i64
    %i2 = tt.ptr_to_int %p2 : !tt.ptr<i8> -> i64
    %i3 = tt.ptr_to_int %p3 : !tt.ptr<i8> -> i64
    %c = arith.cmpi eq, %i2, %i3 : i64
    tt.return %c : i1
  }
  tt.func public @tgt(%p: !tt.ptr<i8>) -> i1 {
    %f = arith.constant false
    tt.return %f : i1
  }
}
