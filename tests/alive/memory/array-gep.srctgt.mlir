// Ported from Alive2: alive-tv/memory/array-gep.src.ll
module {
  tt.func public @src(%p: !tt.ptr<i32>) -> !tt.ptr<i8> {
    %c1 = arith.constant 1 : i32
    %q32 = tt.addptr %p, %c1 : !tt.ptr<i32>, i32
    %q = tt.bitcast %q32 : !tt.ptr<i32> -> !tt.ptr<i8>
    tt.return %q : !tt.ptr<i8>
  }
  tt.func public @tgt(%p: !tt.ptr<i32>) -> !tt.ptr<i8> {
    %p8 = tt.bitcast %p : !tt.ptr<i32> -> !tt.ptr<i8>
    %c4 = arith.constant 4 : i32
    %q = tt.addptr %p8, %c4 : !tt.ptr<i8>, i32
    tt.return %q : !tt.ptr<i8>
  }
}
