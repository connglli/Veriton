// Ported from Alive2: alive-tv/attrs/noundef-ret5.srctgt.ll
// TEST-ARGS: --allow-poison-input
// If rotl is noundef, then (rotl & -4) is also noundef.
module {
  tt.func public @src(%x: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %c61 = arith.constant 61 : i64
    %hi = arith.shli %x, %c3 : i64
    %lo = arith.shrui %x, %c61 : i64
    %rotl = arith.ori %hi, %lo : i64
    %nd = arith.cmpi eq, %rotl, %rotl : i64
    llvm.intr.assume %nd : i1
    %m = arith.constant -4 : i64
    %masked = arith.andi %rotl, %m : i64
    tt.return %masked : i64
  }
  tt.func public @tgt(%x: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %c61 = arith.constant 61 : i64
    %hi = arith.shli %x, %c3 : i64
    %lo = arith.shrui %x, %c61 : i64
    %rotl = arith.ori %hi, %lo : i64
    %nd = arith.cmpi eq, %rotl, %rotl : i64
    llvm.intr.assume %nd : i1
    %m = arith.constant -4 : i64
    %masked = arith.andi %rotl, %m : i64
    %nd_ret = arith.cmpi eq, %masked, %masked : i64
    llvm.intr.assume %nd_ret : i1
    tt.return %masked : i64
  }
}
