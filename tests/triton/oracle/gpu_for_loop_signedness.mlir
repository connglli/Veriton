// Upstream Triton executable test: python/test/unit/language/test_core.py (test_for_loop_operand_signedness)
// Live GPU vs veriton-eval bit-exact cross-check on uint8/uint16 zero-extended scf.for bounds & steps.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i8:[200] --arg=1=buf:i8:[205] --arg=2=buf:i16:[40000] --arg=3=buf:i16:[40005] --arg=4=buf:i64:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_for_signed(%L8: !tt.ptr<i8>, %U8: !tt.ptr<i8>, %L16: !tt.ptr<i16>, %U16: !tt.ptr<i16>, %O: !tt.ptr<i64>) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c1_32 = arith.constant 1 : i32
    %lo8 = tt.load %L8 : !tt.ptr<i8>
    %hi8 = tt.load %U8 : !tt.ptr<i8>
    %lo8e = arith.extui %lo8 : i8 to i32
    %hi8e = arith.extui %hi8 : i8 to i32
    %r0:2 = scf.for %i = %lo8e to %hi8e step %c1_32 iter_args(%cnt = %c0, %tot = %c0) -> (i64, i64) : i32 {
      %nc = arith.addi %cnt, %c1 : i64
      %ie = arith.extsi %i : i32 to i64
      %nt = arith.addi %tot, %ie : i64
      scf.yield %nc, %nt : i64, i64
    }
    %lo16 = tt.load %L16 : !tt.ptr<i16>
    %hi16 = tt.load %U16 : !tt.ptr<i16>
    %lo16e = arith.extui %lo16 : i16 to i32
    %hi16e = arith.extui %hi16 : i16 to i32
    %r1:2 = scf.for %i = %lo16e to %hi16e step %c1_32 iter_args(%cnt = %c0, %tot = %c0) -> (i64, i64) : i32 {
      %nc = arith.addi %cnt, %c1 : i64
      %ie = arith.extsi %i : i32 to i64
      %nt = arith.addi %tot, %ie : i64
      scf.yield %nc, %nt : i64, i64
    }
    %i1 = arith.constant 1 : i32
    %i2 = arith.constant 2 : i32
    %i3 = arith.constant 3 : i32
    tt.store %O, %r0#0 : !tt.ptr<i64>
    %o1 = tt.addptr %O, %i1 : !tt.ptr<i64>, i32
    tt.store %o1, %r0#1 : !tt.ptr<i64>
    %o2 = tt.addptr %O, %i2 : !tt.ptr<i64>, i32
    tt.store %o2, %r1#0 : !tt.ptr<i64>
    %o3 = tt.addptr %O, %i3 : !tt.ptr<i64>, i32
    tt.store %o3, %r1#1 : !tt.ptr<i64>
    tt.return
  }
}
