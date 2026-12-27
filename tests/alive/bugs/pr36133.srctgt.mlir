// Ported from Alive2: alive-tv/bugs/pr36133.srctgt.ll
// ERROR: Source is more defined than target
module {
  tt.func public @src(%global: !tt.ptr<i64>, %arg: i32) -> i32 {
    %c0_i64 = arith.constant 0 : i64
    %c0_i8 = arith.constant 0 : i8
    %c1_i8 = arith.constant 1 : i8
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cm1 = arith.constant -1 : i32
    %tmp = tt.load %global : !tt.ptr<i64>
    %tmp1 = arith.cmpi eq, %tmp, %c0_i64 : i64
    cf.cond_br %tmp1, ^bb3(%c0_i8 : i8), ^bb2
  ^bb2:
    cf.br ^bb3(%c1_i8 : i8)
  ^bb3(%tmp4: i8):
    %tmp5 = arith.cmpi eq, %tmp4, %c0_i8 : i8
    cf.cond_br %tmp5, ^bb7, ^bb6
  ^bb6:
    cf.br ^bb7
  ^bb7:
    %tmp8 = arith.cmpi eq, %arg, %cm1 : i32
    cf.cond_br %tmp8, ^bb9, ^bb10
  ^bb9:
    tt.return %c0 : i32
  ^bb10:
    %tmp11 = arith.cmpi sgt, %arg, %cm1 : i32
    llvm.intr.assume %tmp11 : i1
    tt.return %c1 : i32
  }
  tt.func public @tgt(%global: !tt.ptr<i64>, %arg: i32) -> i32 {
    %c0_i64 = arith.constant 0 : i64
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cm1 = arith.constant -1 : i32
    %tmp = tt.load %global : !tt.ptr<i64>
    %tmp1 = arith.cmpi eq, %tmp, %c0_i64 : i64
    cf.cond_br %tmp1, ^bb10, ^bb7
  ^bb7:
    %tmp8 = arith.cmpi eq, %arg, %cm1 : i32
    cf.cond_br %tmp8, ^bb9, ^bb10
  ^bb9:
    tt.return %c0 : i32
  ^bb10:
    %tmp11 = arith.cmpi sgt, %arg, %cm1 : i32
    llvm.intr.assume %tmp11 : i1
    tt.return %c1 : i32
  }
}
