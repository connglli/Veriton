// Ported from Alive2: alive-tv/non-ub-exploitation/load-gep-inbounds.srctgt.ll
module {
  tt.func public @src(%p: !tt.ptr<i8>) -> i8 {
    %x = tt.load %p : !tt.ptr<i8>
    %c1 = arith.constant 1 : i64
    %q = tt.addptr %p, %c1 : !tt.ptr<i8>, i64
    %v = tt.load %q : !tt.ptr<i8>
    tt.return %v : i8
  }
  tt.func public @tgt(%p: !tt.ptr<i8>) -> i8 {
    %x = tt.load %p : !tt.ptr<i8>
    %c1 = arith.constant 1 : i64
    %q = tt.addptr %p, %c1 : !tt.ptr<i8>, i64
    %v = tt.load %q : !tt.ptr<i8>
    tt.return %v : i8
  }
}
