// Sound: demand-driven grid preconditions enforce 0 <= pid < nprog on axes y and z.
module {
  tt.func public @src() -> i1 {
    %py = tt.get_program_id y : i32
    %ny = tt.get_num_programs y : i32
    %pz = tt.get_program_id z : i32
    %nz = tt.get_num_programs z : i32
    %c0 = arith.constant 0 : i32
    %ok1 = arith.cmpi sge, %py, %c0 : i32
    %ok2 = arith.cmpi slt, %py, %ny : i32
    %ok3 = arith.cmpi sge, %pz, %c0 : i32
    %ok4 = arith.cmpi slt, %pz, %nz : i32
    %a = arith.andi %ok1, %ok2 : i1
    %b = arith.andi %ok3, %ok4 : i1
    %r = arith.andi %a, %b : i1
    tt.return %r : i1
  }
  tt.func public @tgt() -> i1 {
    %true = arith.constant true
    tt.return %true : i1
  }
}
