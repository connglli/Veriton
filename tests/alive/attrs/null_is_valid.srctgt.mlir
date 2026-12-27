// Ported from Alive2: alive-tv/attrs/null_is_valid.srctgt.ll
// ERROR: Source is more defined than target
// Loading from address 0 is not unconditionally UB in flat memory when validRead[0] holds.
module {
  tt.func public @src() -> i8 {
    %c0 = arith.constant 0 : i64
    %null = tt.int_to_ptr %c0 : i64 -> !tt.ptr<i8>
    %v = tt.load %null : !tt.ptr<i8>
    tt.return %v : i8
  }
  tt.func public @tgt() -> i8 {
    %f = arith.constant false
    llvm.intr.assume %f : i1
    %p = ub.poison : i8
    tt.return %p : i8
  }
}
