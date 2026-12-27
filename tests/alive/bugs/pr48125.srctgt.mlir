// Ported from Alive2: alive-tv/bugs/pr48125.srctgt.ll
// TEST-ARGS: --unroll=4
// ERROR: Source is more defined than target
module {
  tt.func public @src(%a: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %p = ub.poison : i32
    cf.br ^for_body(%c0 : i64)
  ^for_body(%iv: i64):
    %ptr = tt.addptr %a, %iv : !tt.ptr<i32>, i64
    tt.store %ptr, %p : !tt.ptr<i32>
    %iv_next = arith.addi %iv, %c1 overflow<nsw, nuw> : i64
    %cond = arith.cmpi ne, %iv_next, %c8 : i64
    cf.cond_br %cond, ^for_body(%iv_next : i64), ^for_exit
  ^for_exit:
    tt.return
  }
  tt.func public @tgt(%a: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %p = ub.poison : i32
    %p0 = tt.addptr %a, %c0 : !tt.ptr<i32>, i64
    tt.store %p0, %p : !tt.ptr<i32>
    %iv1 = arith.addi %c0, %c1 overflow<nsw, nuw> : i64
    %cond1 = arith.cmpi ne, %iv1, %c8 : i64
    cf.cond_br %cond1, ^peel2, ^for_exit
  ^peel2:
    %p1 = tt.addptr %a, %iv1 : !tt.ptr<i32>, i64
    tt.store %p1, %p : !tt.ptr<i32>
    %iv2 = arith.addi %iv1, %c1 overflow<nsw, nuw> : i64
    %cond2 = arith.cmpi ne, %iv2, %c8 : i64
    cf.cond_br %cond2, ^unrolled, ^for_exit
  ^unrolled:
    %p2 = tt.addptr %a, %iv2 : !tt.ptr<i32>, i64
    tt.store %p2, %p : !tt.ptr<i32>
    %p3 = tt.addptr %a, %c3 : !tt.ptr<i32>, i64
    tt.store %p3, %p : !tt.ptr<i32>
    %p4 = tt.addptr %a, %c4 : !tt.ptr<i32>, i64
    tt.store %p4, %p : !tt.ptr<i32>
    %p5 = tt.addptr %a, %c5 : !tt.ptr<i32>, i64
    tt.store %p5, %p : !tt.ptr<i32>
    %p6 = tt.addptr %a, %c6 : !tt.ptr<i32>, i64
    tt.store %p6, %p : !tt.ptr<i32>
    %p7 = tt.addptr %a, %c7 : !tt.ptr<i32>, i64
    tt.store %p7, %p : !tt.ptr<i32>
    %p8 = tt.addptr %a, %c8 : !tt.ptr<i32>, i64
    tt.store %p8, %p : !tt.ptr<i32>
    %p9 = tt.addptr %a, %c9 : !tt.ptr<i32>, i64
    tt.store %p9, %p : !tt.ptr<i32>
    cf.br ^for_exit
  ^for_exit:
    tt.return
  }
}
