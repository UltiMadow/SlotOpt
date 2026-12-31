func.func @main(%x: tensor<4x4xf32> {secret.secret}) -> tensor<4xf32> {
  %z = arith.constant dense<0.0> : tensor<4xf32>
  %a = linalg.reduce ins(%x : tensor<4x4xf32>) outs(%z : tensor<4xf32>) dimensions = [0]
    (%v: f32, %t: f32) {
      %s = arith.addf %v, %t : f32
      linalg.yield %s : f32
    }
  %b = linalg.reduce ins(%x : tensor<4x4xf32>) outs(%z : tensor<4xf32>) dimensions = [1]
    (%v: f32, %t: f32) {
      %s = arith.addf %v, %t : f32
      linalg.yield %s : f32
    }
  %c = arith.addf %a, %b : tensor<4xf32>
  return %c : tensor<4xf32>
}
