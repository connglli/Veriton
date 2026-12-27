// Sound: exercises Z3Wrap constant/identity folding and >16-lane mkAnd/mkOr dedup.
module {
  tt.func public @src(%x: i32, %v: tensor<32xi32>) -> (i32, i32, i1, tensor<32xi32>) {
    %c0 = arith.constant 0 : i32
    %c8 = arith.constant 8 : i32
    %c5 = arith.constant 5 : i32
    %c3 = arith.constant 3 : i32
    %d0 = arith.subi %x, %x : i32
    %x0 = arith.xori %x, %x : i32
    %a1 = arith.andi %x, %x : i32
    %o1 = arith.ori %a1, %x : i32
    %q = arith.divui %o1, %c8 : i32
    %r = arith.remui %o1, %c8 : i32
    %s1 = arith.addi %q, %r : i32
    %k = arith.divui %c8, %c3 : i32
    %m = arith.remui %c5, %c3 : i32
    %sum = arith.addi %d0, %x0 : i32
    %res1 = arith.addi %s1, %sum : i32
    %res2 = arith.addi %k, %m : i32
    %eqSelf = arith.cmpi eq, %x, %x : i32
    %neSelf = arith.cmpi ne, %x, %x : i32
    %leSelf = arith.cmpi sle, %x, %x : i32
    %ltSelf = arith.cmpi slt, %x, %x : i32
    %b1 = arith.andi %eqSelf, %leSelf : i1
    %b2 = arith.ori %neSelf, %ltSelf : i1
    %bf = arith.xori %b1, %b2 : i1
    %z32 = arith.constant dense<0> : tensor<32xi32>
    %tv = arith.addi %v, %z32 : tensor<32xi32>
    tt.return %res1, %res2, %bf, %tv : i32, i32, i1, tensor<32xi32>
  }
  tt.func public @tgt(%x: i32, %v: tensor<32xi32>) -> (i32, i32, i1, tensor<32xi32>) {
    %c3 = arith.constant 3 : i32
    %c7 = arith.constant 7 : i32
    %c4 = arith.constant 4 : i32
    %q = arith.shrui %x, %c3 : i32
    %r = arith.andi %x, %c7 : i32
    %res1 = arith.addi %q, %r : i32
    %true = arith.constant true
    tt.return %res1, %c4, %true, %v : i32, i32, i1, tensor<32xi32>
  }
}
