// Verify dynamic active-index volatile load sequencing handles semantically
// false masks and hoisting volatile loads out of scf.if cleanly.
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
module {
  tt.func @src(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>, %c: i1) -> (i32, i32) {
    %false = arith.constant false
    %dead = tt.load %p, %false {isVolatile = true} : !tt.ptr<i32>
    %live = tt.load %q {isVolatile = true} : !tt.ptr<i32>
    %hoist = scf.if %c -> (i32) {
      %a = tt.load %p {isVolatile = true} : !tt.ptr<i32>
      scf.yield %a : i32
    } else {
      %b = tt.load %q {isVolatile = true} : !tt.ptr<i32>
      scf.yield %b : i32
    }
    tt.return %live, %hoist : i32, i32
  }
  tt.func @tgt(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>, %c: i1) -> (i32, i32) {
    %t = arith.constant true
    %notc = arith.xori %c, %t : i1
    %symfalse = arith.andi %c, %notc : i1
    %dead = tt.load %p, %symfalse {isVolatile = true} : !tt.ptr<i32>
    %live = tt.load %q {isVolatile = true} : !tt.ptr<i32>
    %sel = arith.select %c, %p, %q : !tt.ptr<i32>
    %hoist = tt.load %sel {isVolatile = true} : !tt.ptr<i32>
    tt.return %live, %hoist : i32, i32
  }
}
