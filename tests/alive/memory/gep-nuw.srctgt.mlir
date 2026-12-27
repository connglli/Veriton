// Ported from Alive2: alive-tv/memory/gep-nuw.srctgt.ll
// addptr sign-extends 32-bit offsets to 64-bit before scaling.
module {
  tt.func public @src(%p: !tt.ptr<i8>, %idx: i32) -> !tt.ptr<i8> {
    %gep = tt.addptr %p, %idx : !tt.ptr<i8>, i32
    tt.return %gep : !tt.ptr<i8>
  }
  tt.func public @tgt(%p: !tt.ptr<i8>, %idx: i32) -> !tt.ptr<i8> {
    %tmp = arith.extsi %idx : i32 to i64
    %gep = tt.addptr %p, %tmp : !tt.ptr<i8>, i64
    tt.return %gep : !tt.ptr<i8>
  }
}
