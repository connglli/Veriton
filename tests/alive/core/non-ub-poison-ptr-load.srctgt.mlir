// Ported from Alive2: alive-tv/non-ub-exploitation/poison_ptr_load.srctgt.ll
module {
  tt.func public @src() -> i8 {
    %p = ub.poison : !tt.ptr<i8>
    %y = tt.load %p : !tt.ptr<i8>
    tt.return %y : i8
  }
  tt.func public @tgt() -> i8 {
    %p = ub.poison : !tt.ptr<i8>
    %y = tt.load %p : !tt.ptr<i8>
    tt.return %y : i8
  }
}
