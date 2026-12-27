// Unsound: i128 signed division overflows (UB) when dividing INT128_MIN by -1.
// ERROR: Source is more defined than target
module {
  tt.func public @src(%a: i128, %b: i128) -> i128 {
    %c0 = arith.constant 0 : i128
    %cm1 = arith.constant -1 : i128
    %nz = arith.cmpi ne, %b, %c0 : i128
    %nm1 = arith.cmpi ne, %b, %cm1 : i128
    %safe = arith.andi %nz, %nm1 : i1
    %r = scf.if %safe -> (i128) {
      %q = arith.divsi %a, %b : i128
      scf.yield %q : i128
    } else {
      scf.yield %c0 : i128
    }
    tt.return %r : i128
  }
  tt.func public @tgt(%a: i128, %b: i128) -> i128 {
    %c0 = arith.constant 0 : i128
    %nz = arith.cmpi ne, %b, %c0 : i128
    %r = scf.if %nz -> (i128) {
      %q = arith.divsi %a, %b : i128
      scf.yield %q : i128
    } else {
      scf.yield %c0 : i128
    }
    tt.return %r : i128
  }
}
