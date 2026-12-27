// Ported from Alive2: alive-tv/ptr-arithmetic-fail.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%srcp: !tt.ptr<i8>, %lower: !tt.ptr<i8>, %upper: !tt.ptr<i8>, %N: i8, %step: i8) -> i4 {
    %n64 = arith.extsi %N : i8 to i64
    %src_end = tt.addptr %srcp, %n64 : !tt.ptr<i8>, i64
    %src_i = tt.ptr_to_int %srcp : !tt.ptr<i8> -> i64
    %end_i = tt.ptr_to_int %src_end : !tt.ptr<i8> -> i64
    %lo_i = tt.ptr_to_int %lower : !tt.ptr<i8> -> i64
    %hi_i = tt.ptr_to_int %upper : !tt.ptr<i8> -> i64
    %cmp_start = arith.cmpi ult, %src_i, %lo_i : i64
    %cmp_end = arith.cmpi uge, %end_i, %hi_i : i64
    %or0 = arith.ori %cmp_start, %cmp_end : i1
    cf.cond_br %or0, ^trap, ^step_check
  ^trap:
    %c2 = arith.constant 2 : i4
    tt.return %c2 : i4
  ^step_check:
    %c0_8 = arith.constant 0 : i8
    %step_pos = arith.cmpi uge, %step, %c0_8 : i8
    %step_ult = arith.cmpi ult, %step, %N : i8
    %and_step = arith.andi %step_pos, %step_ult : i1
    cf.cond_br %and_step, ^ptr_check, ^exit
  ^ptr_check:
    %s64 = arith.extsi %step : i8 to i64
    %src_step = tt.addptr %srcp, %s64 : !tt.ptr<i8>, i64
    %st_i = tt.ptr_to_int %src_step : !tt.ptr<i8> -> i64
    %cs = arith.cmpi ult, %st_i, %lo_i : i64
    %ce = arith.cmpi uge, %st_i, %hi_i : i64
    %or_chk = arith.ori %cs, %ce : i1
    cf.cond_br %or_chk, ^trap, ^exit
  ^exit:
    %c3 = arith.constant 3 : i4
    tt.return %c3 : i4
  }
  tt.func public @tgt(%srcp: !tt.ptr<i8>, %lower: !tt.ptr<i8>, %upper: !tt.ptr<i8>, %N: i8, %step: i8) -> i4 {
    %n64 = arith.extsi %N : i8 to i64
    %src_end = tt.addptr %srcp, %n64 : !tt.ptr<i8>, i64
    %src_i = tt.ptr_to_int %srcp : !tt.ptr<i8> -> i64
    %end_i = tt.ptr_to_int %src_end : !tt.ptr<i8> -> i64
    %lo_i = tt.ptr_to_int %lower : !tt.ptr<i8> -> i64
    %hi_i = tt.ptr_to_int %upper : !tt.ptr<i8> -> i64
    %cmp_start = arith.cmpi ult, %src_i, %lo_i : i64
    %cmp_end = arith.cmpi uge, %end_i, %hi_i : i64
    %or0 = arith.ori %cmp_start, %cmp_end : i1
    cf.cond_br %or0, ^trap, ^step_check
  ^trap:
    %c2 = arith.constant 2 : i4
    tt.return %c2 : i4
  ^step_check:
    %c0_8 = arith.constant 0 : i8
    %step_pos = arith.cmpi uge, %step, %c0_8 : i8
    %step_ult = arith.cmpi ult, %step, %N : i8
    %and_step = arith.andi %step_pos, %step_ult : i1
    cf.cond_br %and_step, ^ptr_check, ^exit
  ^ptr_check:
    %f = arith.constant false
    cf.cond_br %f, ^trap, ^exit
  ^exit:
    %c3 = arith.constant 3 : i4
    tt.return %c3 : i4
  }
}
