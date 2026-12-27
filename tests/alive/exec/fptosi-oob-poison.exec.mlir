// Ported from Alive2: alive-tv/fp/fptosi-nonpoison.srctgt.ll
// TEST-ARGS: --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
module {
  tt.func public @main(%x: f16) -> i8 {
    %v = arith.fptosi %x : f16 to i8
    tt.return %v : i8
  }
}
