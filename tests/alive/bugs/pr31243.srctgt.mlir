// Ported from Alive2: alive-tv/bugs/pr31243.srctgt.ll
// ERROR: Source is more defined than target
module {
  tt.func public @src(%v1: i8, %v2: i8, %v3: i8, %v4: i8, %ptr: !tt.ptr<i8>) -> i32 {
    %c0 = arith.constant 0 : i8
    %c1 = arith.constant 1 : i8
    %c30 = arith.constant 30 : i8
    %c29 = arith.constant 29 : i8
    %c48 = arith.constant 48 : i8
    %c67 = arith.constant 67 : i8
    %c60 = arith.constant 60 : i8
    %c58 = arith.constant 58 : i8
    %c96 = arith.constant 96 : i8
    %cm122 = arith.constant -122 : i8

    %xor1 = arith.xori %c0, %v1 : i8
    %xor2 = arith.xori %c0, %v2 : i8
    %xor3 = arith.xori %c0, %v3 : i8
    %xor4 = arith.xori %c0, %v4 : i8

    %add1 = arith.addi %xor1, %c30 : i8
    %add2 = arith.addi %xor2, %c29 : i8
    %add3 = arith.addi %xor3, %c48 : i8
    %add4 = arith.addi %xor4, %c67 : i8

    %shl1 = arith.shli %xor1, %c1 : i8
    %shl2 = arith.shli %xor2, %c1 : i8
    %shl3 = arith.shli %xor3, %c1 : i8
    %shl4 = arith.shli %xor4, %c1 : i8

    %and1 = arith.andi %shl1, %c60 : i8
    %and2 = arith.andi %shl2, %c58 : i8
    %and3 = arith.andi %shl3, %c96 : i8
    %and4 = arith.andi %shl4, %cm122 : i8

    %sub1 = arith.subi %add1, %and1 : i8
    %sub2 = arith.subi %add2, %and2 : i8
    %sub3 = arith.subi %add3, %and3 : i8
    %sub4 = arith.subi %add4, %and4 : i8

    %tmp1 = arith.xori %sub1, %c30 : i8
    %tmp2 = arith.xori %sub2, %c29 : i8
    %tmp3 = arith.xori %sub3, %c48 : i8
    %tmp4 = arith.xori %sub4, %c67 : i8

    %idx1 = arith.extui %tmp1 : i8 to i32
    %idx2 = arith.extui %tmp2 : i8 to i32
    %idx3 = arith.extui %tmp3 : i8 to i32
    %idx4 = arith.extui %tmp4 : i8 to i32

    %p1 = tt.addptr %ptr, %idx1 : !tt.ptr<i8>, i32
    %p2 = tt.addptr %ptr, %idx2 : !tt.ptr<i8>, i32
    %p3 = tt.addptr %ptr, %idx3 : !tt.ptr<i8>, i32
    %p4 = tt.addptr %ptr, %idx4 : !tt.ptr<i8>, i32

    %l1 = tt.load %p1 : !tt.ptr<i8>
    %l2 = tt.load %p2 : !tt.ptr<i8>
    %l3 = tt.load %p3 : !tt.ptr<i8>
    %l4 = tt.load %p4 : !tt.ptr<i8>

    %conv1 = arith.extui %l1 : i8 to i32
    %conv2 = arith.extui %l2 : i8 to i32
    %conv3 = arith.extui %l3 : i8 to i32
    %conv4 = arith.extui %l4 : i8 to i32

    %sum1 = arith.addi %conv1, %conv2 overflow<nsw, nuw> : i32
    %sum2 = arith.addi %sum1, %conv3 overflow<nsw, nuw> : i32
    %sum3 = arith.addi %sum2, %conv4 overflow<nsw, nuw> : i32
    tt.return %sum3 : i32
  }
  tt.func public @tgt(%v1: i8, %v2: i8, %v3: i8, %v4: i8, %ptr: !tt.ptr<i8>) -> i32 {
    %s1 = tt.splat %v1 : i8 -> tensor<1xi8>
    %s2 = tt.splat %v2 : i8 -> tensor<1xi8>
    %s3 = tt.splat %v3 : i8 -> tensor<1xi8>
    %s4 = tt.splat %v4 : i8 -> tensor<1xi8>
    %j12 = tt.join %s1, %s2 : tensor<1xi8> -> tensor<1x2xi8>
    %j34 = tt.join %s3, %s4 : tensor<1xi8> -> tensor<1x2xi8>
    %r12 = tt.reshape %j12 : tensor<1x2xi8> -> tensor<2xi8>
    %r34 = tt.reshape %j34 : tensor<1x2xi8> -> tensor<2xi8>
    %jm = tt.join %r12, %r34 : tensor<2xi8> -> tensor<2x2xi8>
    %tm = tt.trans %jm {order = array<i32: 1, 0>} : tensor<2x2xi8> -> tensor<2x2xi8>
    %vec = tt.reshape %tm : tensor<2x2xi8> -> tensor<4xi8>

    %vz = arith.constant dense<0> : tensor<4xi8>
    %vone = arith.constant dense<1> : tensor<4xi8>
    %va = arith.constant dense<[30, 29, 48, 67]> : tensor<4xi8>
    %vm = arith.constant dense<[60, 58, 96, -122]> : tensor<4xi8>

    %x4 = arith.xori %vz, %vec : tensor<4xi8>
    %a5 = arith.addi %va, %x4 : tensor<4xi8>
    %s6 = arith.shli %x4, %vone : tensor<4xi8>
    %n7 = arith.andi %vm, %s6 : tensor<4xi8>
    %b8 = arith.subi %a5, %n7 : tensor<4xi8>
    %r9 = arith.xori %va, %b8 : tensor<4xi8>
    %z10 = arith.extui %r9 : tensor<4xi8> to tensor<4xi32>
    %t11 = arith.trunci %z10 : tensor<4xi32> to tensor<4xi8>

    %i0 = arith.constant dense<[0]> : tensor<1xi32>
    %i1 = arith.constant dense<[1]> : tensor<1xi32>
    %i2 = arith.constant dense<[2]> : tensor<1xi32>
    %i3 = arith.constant dense<[3]> : tensor<1xi32>
    %e0t = tt.gather %t11[%i0] {axis = 0 : i32} : (tensor<4xi8>, tensor<1xi32>) -> tensor<1xi8>
    %e1t = tt.gather %t11[%i1] {axis = 0 : i32} : (tensor<4xi8>, tensor<1xi32>) -> tensor<1xi8>
    %e2t = tt.gather %t11[%i2] {axis = 0 : i32} : (tensor<4xi8>, tensor<1xi32>) -> tensor<1xi8>
    %e3t = tt.gather %t11[%i3] {axis = 0 : i32} : (tensor<4xi8>, tensor<1xi32>) -> tensor<1xi8>
    %e0 = tt.unsplat %e0t : tensor<1xi8>
    %e1 = tt.unsplat %e1t : tensor<1xi8>
    %e2 = tt.unsplat %e2t : tensor<1xi8>
    %e3 = tt.unsplat %e3t : tensor<1xi8>

    %idx1 = arith.extsi %e0 : i8 to i32
    %idx2 = arith.extsi %e1 : i8 to i32
    %idx3 = arith.extsi %e2 : i8 to i32
    %idx4 = arith.extsi %e3 : i8 to i32

    %p1 = tt.addptr %ptr, %idx1 : !tt.ptr<i8>, i32
    %p2 = tt.addptr %ptr, %idx2 : !tt.ptr<i8>, i32
    %p3 = tt.addptr %ptr, %idx3 : !tt.ptr<i8>, i32
    %p4 = tt.addptr %ptr, %idx4 : !tt.ptr<i8>, i32

    %l1 = tt.load %p1 : !tt.ptr<i8>
    %l2 = tt.load %p2 : !tt.ptr<i8>
    %l3 = tt.load %p3 : !tt.ptr<i8>
    %l4 = tt.load %p4 : !tt.ptr<i8>

    %conv1 = arith.extui %l1 : i8 to i32
    %conv2 = arith.extui %l2 : i8 to i32
    %conv3 = arith.extui %l3 : i8 to i32
    %conv4 = arith.extui %l4 : i8 to i32

    %sum1 = arith.addi %conv1, %conv2 overflow<nsw, nuw> : i32
    %sum2 = arith.addi %sum1, %conv3 overflow<nsw, nuw> : i32
    %sum3 = arith.addi %sum2, %conv4 overflow<nsw, nuw> : i32
    tt.return %sum3 : i32
  }
}
