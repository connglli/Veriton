// Ported from Alive2: alive-tv/attrs/range.srctgt.ll
// ERROR: Target is more poisonous than source
// ctpop(0) = 0 violates range(1, 33) -> poison; src guards x != 0 via select, tgt does not.
module {
  tt.func public @src(%x: i32) -> i1 {
    %z = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c32 = arith.constant 32 : i32
    %cmp1 = arith.cmpi ne, %x, %z : i32
    %raw = math.ctpop %x : i32
    %d = arith.subi %raw, %c1 : i32
    %in = arith.cmpi ult, %d, %c32 : i32
    %p = ub.poison : i32
    %popcnt = arith.select %in, %raw, %p : i32
    %cmp2 = arith.cmpi ult, %popcnt, %c2 : i32
    %f = arith.constant false
    %sel = arith.select %cmp1, %cmp2, %f : i1
    tt.return %sel : i1
  }
  tt.func public @tgt(%x: i32) -> i1 {
    %c1 = arith.constant 1 : i32
    %c32 = arith.constant 32 : i32
    %raw = math.ctpop %x : i32
    %d = arith.subi %raw, %c1 : i32
    %in = arith.cmpi ult, %d, %c32 : i32
    %p = ub.poison : i32
    %popcnt = arith.select %in, %raw, %p : i32
    %sel = arith.cmpi eq, %popcnt, %c1 : i32
    tt.return %sel : i1
  }
}
