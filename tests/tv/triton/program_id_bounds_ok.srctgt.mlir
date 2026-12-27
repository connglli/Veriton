// Sound: 0 <= get_program_id(x) < get_num_programs(x).
module {
  tt.func public @src() -> i1 {
    %pid = tt.get_program_id x : i32
    %n = tt.get_num_programs x : i32
    %c0 = arith.constant 0 : i32
    %ge = arith.cmpi sge, %pid, %c0 : i32
    %lt = arith.cmpi slt, %pid, %n : i32
    %ok = arith.andi %ge, %lt : i1
    tt.return %ok : i1
  }
  tt.func public @tgt() -> i1 {
    %t = arith.constant true
    tt.return %t : i1
  }
}
