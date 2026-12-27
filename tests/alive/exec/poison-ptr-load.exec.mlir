// Ported from Alive2: alive-tv/non-ub-exploitation/poison_ptr_load.srctgt.ll
// CHECK: Status: Always UB
// CHECK-NOT: Sample defined execution
module {
  tt.func public @main() -> i8 {
    %p = ub.poison : !tt.ptr<i8>
    %y = tt.load %p : !tt.ptr<i8>
    tt.return %y : i8
  }
}
