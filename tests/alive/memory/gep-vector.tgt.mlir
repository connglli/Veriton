// Ported from Alive2: alive-tv/memory/gep-vector.tgt.ll
module {
  tt.func public @f(%x: tensor<2x!tt.ptr<i8>>) -> tensor<2x!tt.ptr<i8>> {
    %o = arith.constant dense<[1, 1]> : tensor<2xi64>
    %y = tt.addptr %x, %o : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    tt.return %y : tensor<2x!tt.ptr<i8>>
  }
  tt.func public @test6b(%X: tensor<2xi32>, %P: tensor<2x!tt.ptr<i32>>) -> tensor<2xi1> {
    %cm1 = arith.constant dense<-1> : tensor<2xi32>
    %a = arith.cmpi eq, %X, %cm1 : tensor<2xi32>
    tt.return %a : tensor<2xi1>
  }
  tt.func public @vectorindex1(%block: !tt.ptr<i8>) -> tensor<2x!tt.ptr<i8>> {
    %sp = tt.splat %block : !tt.ptr<i8> -> tensor<2x!tt.ptr<i8>>
    %off = arith.constant dense<[8192, 16384]> : tensor<2xi64>
    %p = tt.addptr %sp, %off : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    tt.return %p : tensor<2x!tt.ptr<i8>>
  }
}
