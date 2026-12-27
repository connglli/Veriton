// Unsound: splitting addptr(%p, %a +_i16 %b) miscompiles on i16 wraparound even
// without ptr_to_int, and compact pointer bitwidth must still catch it.
// ERROR: Source is more defined than target
module {
  tt.func public @src(%p: !tt.ptr<i32>, %a: i16, %v: i32) {
    %c1 = arith.constant 1 : i16
    %s = arith.addi %a, %c1 : i16
    %q = tt.addptr %p, %s : !tt.ptr<i32>, i16
    tt.store %q, %v : !tt.ptr<i32>
    tt.return
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %a: i16, %v: i32) {
    %c1 = arith.constant 1 : i16
    %q0 = tt.addptr %p, %a : !tt.ptr<i32>, i16
    %q = tt.addptr %q0, %c1 : !tt.ptr<i32>, i16
    tt.store %q, %v : !tt.ptr<i32>
    tt.return
  }
}
