// Buggy target: picks rightmost index on ties instead of leftmost.
module {
  tt.func public @k_tie_left(%X: !tt.ptr<i32>, %O: !tt.ptr<i32>) {
    %idx = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %xb = tt.splat %X : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %xp = tt.addptr %xb, %idx : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %x = tt.load %xp : tensor<4x!tt.ptr<i32>>
    %v, %i = "tt.reduce"(%x, %idx) <{axis = 0 : i32}> ({
    ^bb0(%av: i32, %ai: i32, %bv: i32, %bi: i32):
      %gt = arith.cmpi sgt, %av, %bv : i32
      %eq = arith.cmpi eq, %av, %bv : i32
      %gti = arith.cmpi sgt, %ai, %bi : i32
      %tie = arith.andi %eq, %gti : i1
      %pick = arith.ori %gt, %tie : i1
      %rv = arith.select %pick, %av, %bv : i32
      %ri = arith.select %pick, %ai, %bi : i32
      tt.reduce.return %rv, %ri : i32, i32
    }) : (tensor<4xi32>, tensor<4xi32>) -> (i32, i32)
    tt.store %O, %i : !tt.ptr<i32>
    tt.return
  }
}
