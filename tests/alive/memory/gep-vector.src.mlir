// Ported from Alive2: alive-tv/memory/gep-vector.src.ll
module {
  tt.func public @f(%x: tensor<2x!tt.ptr<i8>>) -> tensor<2x!tt.ptr<i8>> {
    %o1 = arith.constant dense<[0, 1]> : tensor<2xi64>
    %o2 = arith.constant dense<[1, 0]> : tensor<2xi64>
    %y = tt.addptr %x, %o1 : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    %z = tt.addptr %y, %o2 : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    tt.return %z : tensor<2x!tt.ptr<i8>>
  }
  tt.func public @test6b(%X: tensor<2xi32>, %P: tensor<2x!tt.ptr<i32>>) -> tensor<2xi1> {
    %c1 = arith.constant dense<1> : tensor<2xi64>
    %P1 = tt.addptr %P, %c1 : tensor<2x!tt.ptr<i32>>, tensor<2xi64>
    %A = tt.addptr %P1, %X : tensor<2x!tt.ptr<i32>>, tensor<2xi32>
    %Ai = tt.ptr_to_int %A : tensor<2x!tt.ptr<i32>> -> tensor<2xi64>
    %Bi = tt.ptr_to_int %P : tensor<2x!tt.ptr<i32>> -> tensor<2xi64>
    %C = arith.cmpi eq, %Ai, %Bi : tensor<2xi64>
    tt.return %C : tensor<2xi1>
  }
  tt.func public @vectorindex1(%block: !tt.ptr<i8>) -> tensor<2x!tt.ptr<i8>> {
    %sp = tt.splat %block : !tt.ptr<i8> -> tensor<2x!tt.ptr<i8>>
    %row = arith.constant dense<[0, 8192]> : tensor<2xi64>
    %col = arith.constant dense<8192> : tensor<2xi64>
    %p1 = tt.addptr %sp, %row : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    %p2 = tt.addptr %p1, %col : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    tt.return %p2 : tensor<2x!tt.ptr<i8>>
  }
}
