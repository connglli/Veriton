// Ported from Alive2: alive-tv/bugs/pr23038.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%call: i8) -> i32 {
    %cm3 = arith.constant -3.0 : f32
    %conv1 = arith.sitofp %call : i8 to f32
    %mul = arith.mulf %conv1, %cm3 : f32
    %conv2 = arith.fptosi %mul : f32 to i8
    %conv3 = arith.extsi %conv2 : i8 to i32
    tt.return %conv3 : i32
  }
  tt.func public @tgt(%call: i8) -> i32 {
    %c0 = arith.constant 0 : i32
    %v1 = arith.extsi %call : i8 to i32
    %mul1 = arith.muli %v1, %c0 : i32
    %v2 = arith.trunci %mul1 : i32 to i8
    %conv3 = arith.extsi %v2 : i8 to i32
    tt.return %conv3 : i32
  }
}
