// Ported from Alive2: alive-tv/attrs/align-intro-withnoundef.srctgt.ll
// ERROR: Source is more defined than target
// Strengthening parameter precondition by introducing tt.divisibility = 4 on @tgt is unsound.
module {
  tt.func public @src(%p: !tt.ptr<i8>) -> !tt.ptr<i8> {
    tt.return %p : !tt.ptr<i8>
  }
  tt.func public @tgt(%p: !tt.ptr<i8> {tt.divisibility = 4 : i32}) -> !tt.ptr<i8> {
    tt.return %p : !tt.ptr<i8>
  }
}
