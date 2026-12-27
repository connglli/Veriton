// Ported from Alive2: alive-tv/easy-2.ident.ll
// TEST-ARGS: --arg=0=4 --check-ub --check-poison
// CHECK: Status: UB-free
// CHECK: ret_0 = #x0000000b
// CHECK: Return poison: unreachable
module {
  tt.func public @foo(%a: i32, %b: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %c10 = arith.constant 10 : i32
    %c7 = arith.constant 7 : i32
    %c5 = arith.constant 5 : i32
    %x1 = arith.addi %a, %c1 : i32
    %x2 = arith.muli %x1, %c10 : i32
    %x3 = arith.addi %x2, %c7 : i32
    %x4 = arith.divui %x3, %c5 : i32
    tt.return %x4 : i32
  }
}
