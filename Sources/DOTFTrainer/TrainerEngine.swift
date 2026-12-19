// (c) 2026 and onwards The vChewing Project (LGPL v3.0 License or later).
// ====================
// This code is released under the SPDX-License-Identifier: `LGPL-3.0-or-later`.

import Accelerate
import Foundation

// MARK: - LayerCache

private final class LayerCache {
  // MARK: Lifecycle

  init(maxN: Int, config: TrainerConfig, batchSize: Int) {
    let d = config.dim
    let f = config.ffn
    let attentionCount = batchSize * config.heads * config.ctx * config.ctx
    self.xhat1 = [Float](repeating: 0, count: maxN * d)
    self.inv1 = [Float](repeating: 0, count: maxN)
    self.ln1Out = [Float](repeating: 0, count: maxN * d)
    self.qkv = [Float](repeating: 0, count: maxN * 3 * d)
    self.attention = [Float](repeating: 0, count: attentionCount)
    self.attOut = [Float](repeating: 0, count: maxN * d)
    self.xhat2 = [Float](repeating: 0, count: maxN * d)
    self.inv2 = [Float](repeating: 0, count: maxN)
    self.ln2Out = [Float](repeating: 0, count: maxN * d)
    self.ff1 = [Float](repeating: 0, count: maxN * f)
    self.ff2 = [Float](repeating: 0, count: maxN * f)
  }

  // MARK: Internal

  var xhat1: [Float]
  var inv1: [Float]
  var ln1Out: [Float]
  var qkv: [Float]
  var attention: [Float]
  var attOut: [Float]
  var xhat2: [Float]
  var inv2: [Float]
  var ln2Out: [Float]
  var ff1: [Float]
  var ff2: [Float]
}

// MARK: - TrainerWorkspace

private final class TrainerWorkspace {
  // MARK: Lifecycle

  init(maxN: Int, config: TrainerConfig, batchSize: Int) {
    let d = config.dim
    let f = config.ffn
    let v = config.vocabSize
    self.h = [Float](repeating: 0, count: maxN * d)
    self.h2 = [Float](repeating: 0, count: maxN * d)
    self.tmpD = [Float](repeating: 0, count: maxN * d)
    self.dH = [Float](repeating: 0, count: maxN * d)
    self.dH2 = [Float](repeating: 0, count: maxN * d)
    self.tmpFF = [Float](repeating: 0, count: maxN * f)
    self.geluScratch = [Float](repeating: 0, count: maxN * f)
    self.dQKV = [Float](repeating: 0, count: maxN * 3 * d)
    self.xhatF = [Float](repeating: 0, count: maxN * d)
    self.invF = [Float](repeating: 0, count: maxN)
    self.xnf = [Float](repeating: 0, count: maxN * d)
    self.logits = [Float](repeating: 0, count: maxN * v)
    self.dlogits = [Float](repeating: 0, count: maxN * v)
    let attentionCount = batchSize * config.heads * config.ctx * config.ctx
    self.dAttention = [Float](repeating: 0, count: attentionCount)
    self.dScores = [Float](repeating: 0, count: attentionCount)
  }

  // MARK: Internal

  var h: [Float]
  var h2: [Float]
  var tmpD: [Float]
  var dH: [Float]
  var dH2: [Float]
  var tmpFF: [Float]
  var geluScratch: [Float]
  var dQKV: [Float]
  var xhatF: [Float]
  var invF: [Float]
  var xnf: [Float]
  var logits: [Float]
  var dlogits: [Float]
  var dAttention: [Float]
  var dScores: [Float]
}

// MARK: - TrainerEngine

final class TrainerEngine {
  // MARK: Lifecycle

  init(config: TrainerConfig, batchSize: Int, seed: UInt64) throws {
    guard config.layers >= 1, config.heads >= 1, config.dim >= 1,
          config.dim % config.heads == 0, config.ffn >= 1, config.ctx >= 4,
          config.vocabSize == config.chars.count + 3, batchSize >= 1
    else {
      throw makeTrainerError("invalid training config")
    }
    self.config = config
    self.batchSize = batchSize
    let maxN = batchSize * config.ctx
    self.maxN = maxN
    self.paramNames = allTensorNames(config)
    self.workspace = TrainerWorkspace(maxN: maxN, config: config, batchSize: batchSize)
    self.caches = (0 ..< config.layers).map { _ in
      LayerCache(maxN: maxN, config: config, batchSize: batchSize)
    }
    self.params = [:]
    self.grads = [:]
    self.adamM = [:]
    self.adamV = [:]
    let maxTensorCount = max(
      config.vocabSize * config.dim,
      config.dim * 3 * config.dim,
      config.dim * config.ffn,
      config.ffn * config.dim,
      1
    )
    self.updateScratch1 = [Float](repeating: 0, count: maxTensorCount)
    self.updateScratch2 = [Float](repeating: 0, count: maxTensorCount)
    var rng = SplitMix64(seed: seed)
    for name in paramNames {
      let shape = try Self.shape(for: name, config: config)
      let tensor = Self.makeInitialTensor(name: name, shape: shape, config: config, rng: &rng)
      params[name] = tensor
      grads[name] = Tensor(name: name, shape: shape, repeating: 0)
      adamM[name] = Tensor(name: name, shape: shape, repeating: 0)
      adamV[name] = Tensor(name: name, shape: shape, repeating: 0)
    }
  }

  // MARK: Internal

  struct GradientCheckResult {
    var maxAbsoluteError: Double
    var maxRelativeError: Double
    var checked: Int
    var worst: String
  }

  let config: TrainerConfig
  let batchSize: Int

  var parameterCount: Int {
    params.values.reduce(0) { $0 + $1.count }
  }

  func lossAndGrads(x: [Int], y: [Int], mask: [Bool], batch: Int, time: Int) -> Double {
    zeroGrads()
    let loss = forward(x: x, y: y, mask: mask, batch: batch, time: time)
    backward(x: x, batch: batch, time: time)
    return loss
  }

  func writeModel(to path: String) throws -> Data {
    try saveDOTFModel(path: path, params: params, config: config)
  }

  func gradientCheck(
    x: [Int], y: [Int], mask: [Bool], batch: Int, time: Int,
    seed: UInt64, epsilon: Float = 1e-2
  ) throws
    -> GradientCheckResult {
    _ = lossAndGrads(x: x, y: y, mask: mask, batch: batch, time: time)
    var rng = SplitMix64(seed: seed)
    var checks = [(String, Int, Double)]()
    for name in paramNames {
      guard let tensor = params[name], let grad = grads[name] else { continue }
      let picks = min(2, tensor.count)
      for _ in 0 ..< picks {
        let index = rng.nextIndex(tensor.count)
        checks.append((name, index, Double(grad.data[index])))
      }
    }
    var maxAbsolute = 0.0
    var maxRelative = 0.0
    var worst = ""
    for (name, index, analytic) in checks {
      guard let tensor = params[name] else { continue }
      let original = tensor.data[index]
      tensor.data[index] = original + epsilon
      let plus = forward(x: x, y: y, mask: mask, batch: batch, time: time)
      tensor.data[index] = original - epsilon
      let minus = forward(x: x, y: y, mask: mask, batch: batch, time: time)
      tensor.data[index] = original
      let numeric = (plus - minus) / (2.0 * Double(epsilon))
      let absolute = abs(numeric - analytic)
      let relative = absolute / max(1e-4, abs(numeric) + abs(analytic))
      if absolute > maxAbsolute { maxAbsolute = absolute }
      if relative > maxRelative {
        maxRelative = relative
        worst = "\(name)[\(index)] analytic=\(analytic) numeric=\(numeric)"
      }
    }
    return GradientCheckResult(
      maxAbsoluteError: maxAbsolute,
      maxRelativeError: maxRelative,
      checked: checks.count,
      worst: worst
    )
  }

  func step(
    x: [Int], y: [Int], mask: [Bool], batch: Int, time: Int,
    step: Int, learningRate: Float,
    beta1: Float = 0.9, beta2: Float = 0.95,
    eps: Float = 1e-8, weightDecay: Float = 0.01
  ) throws
    -> (loss: Double, gnorm: Double) {
    let loss = lossAndGrads(x: x, y: y, mask: mask, batch: batch, time: time)
    guard loss.isFinite else {
      throw makeTrainerError("non-finite loss at step \(step)")
    }
    var rawNorm = 0.0
    for name in paramNames {
      guard let grad = grads[name] else { continue }
      rawNorm += sumOfSquares(grad.data)
    }
    guard rawNorm.isFinite else {
      throw makeTrainerError("non-finite gradient at step \(step)")
    }
    let gnorm = sqrt(rawNorm)
    if gnorm > 1.0 {
      let scale = Float(1.0 / gnorm)
      for name in paramNames {
        guard let grad = grads[name] else { continue }
        var scalar = scale
        grad.data.withUnsafeMutableBufferPointer { buffer in
          guard let base = buffer.baseAddress else { return }
          vDSP_vsmul(base, 1, &scalar, base, 1, vDSP_Length(buffer.count))
        }
      }
    }

    let bias1 = Float(1.0 - pow(Double(beta1), Double(step)))
    let bias2 = Float(1.0 - pow(Double(beta2), Double(step)))
    let invBias1 = 1.0 / bias1
    let invBias2 = 1.0 / bias2
    let oneMinusBeta1 = 1.0 - beta1
    let oneMinusBeta2 = 1.0 - beta2
    let negLearningRate = -learningRate
    for name in paramNames {
      guard let param = params[name],
            let grad = grads[name],
            let m = adamM[name],
            let v = adamV[name]
      else { continue }
      let count = param.count
      guard count > 0 else { continue }
      let length = vDSP_Length(count)
      let decay = param.isMatrix ? weightDecay : 0
      param.data.withUnsafeBufferPointer { pBuf in
        grad.data.withUnsafeMutableBufferPointer { gBuf in
          guard let pBase = pBuf.baseAddress, let gBase = gBuf.baseAddress else { return }
          if decay != 0 {
            var d = decay
            vDSP_vsma(pBase, 1, &d, gBase, 1, gBase, 1, length)
          }
        }
      }
      m.data.withUnsafeMutableBufferPointer { mBuf in
        grad.data.withUnsafeBufferPointer { gBuf in
          guard let mBase = mBuf.baseAddress, let gBase = gBuf.baseAddress else { return }
          var b1 = beta1
          var s1 = oneMinusBeta1
          vDSP_vsmul(mBase, 1, &b1, mBase, 1, length)
          vDSP_vsma(gBase, 1, &s1, mBase, 1, mBase, 1, length)
        }
      }
      v.data.withUnsafeMutableBufferPointer { vBuf in
        grad.data.withUnsafeBufferPointer { gBuf in
          updateScratch2.withUnsafeMutableBufferPointer { scratch in
            guard let vBase = vBuf.baseAddress, let gBase = gBuf.baseAddress,
                  let scratchBase = scratch.baseAddress
            else { return }
            var b2 = beta2
            var s2 = oneMinusBeta2
            vDSP_vsmul(vBase, 1, &b2, vBase, 1, length)
            vDSP_vsq(gBase, 1, scratchBase, 1, length)
            vDSP_vsma(scratchBase, 1, &s2, vBase, 1, vBase, 1, length)
          }
        }
      }
      updateScratch1.withUnsafeMutableBufferPointer { scratch1 in
        updateScratch2.withUnsafeMutableBufferPointer { scratch2 in
          m.data.withUnsafeBufferPointer { mBuf in
            v.data.withUnsafeBufferPointer { vBuf in
              param.data.withUnsafeMutableBufferPointer { pBuf in
                guard let s1Base = scratch1.baseAddress, let s2Base = scratch2.baseAddress,
                      let mBase = mBuf.baseAddress, let vBase = vBuf.baseAddress,
                      let pBase = pBuf.baseAddress
                else { return }
                var ib1 = invBias1
                var ib2 = invBias2
                var epsilon = eps
                var negLR = negLearningRate
                vDSP_vsmul(mBase, 1, &ib1, s1Base, 1, length)
                vDSP_vsmul(vBase, 1, &ib2, s2Base, 1, length)
                vectorSqrtInPlace(s2Base, count: count)
                vDSP_vsadd(s2Base, 1, &epsilon, s2Base, 1, length)
                // vDSP_vdiv takes B first and A second (C = A / B).
                vDSP_vdiv(s2Base, 1, s1Base, 1, s1Base, 1, length)
                vDSP_vsma(s1Base, 1, &negLR, pBase, 1, pBase, 1, length)
              }
            }
          }
        }
      }
    }
    return (loss, gnorm)
  }

  // MARK: Private

  private let maxN: Int
  private let paramNames: [String]
  private var params: [String: Tensor]
  private var grads: [String: Tensor]
  private var adamM: [String: Tensor]
  private var adamV: [String: Tensor]
  private var updateScratch1: [Float]
  private var updateScratch2: [Float]
  private let workspace: TrainerWorkspace
  private let caches: [LayerCache]

  private static func shape(for name: String, config: TrainerConfig) throws -> [Int] {
    let d = config.dim
    let f = config.ffn
    let v = config.vocabSize
    switch name {
    case "tok_emb": return [v, d]
    case "pos_emb": return [config.ctx, d]
    case "lnf_b", "lnf_g": return [d]
    case "wout": return [d, v]
    case "bout": return [v]
    default:
      guard name.hasPrefix("l"), let dot = name.firstIndex(of: ".") else {
        throw makeTrainerError("unknown tensor \(name)")
      }
      let suffix = String(name[name.index(after: dot)...])
      switch suffix {
      case "b2", "bo", "ln1_b", "ln1_g", "ln2_b", "ln2_g": return [d]
      case "wqkv": return [d, 3 * d]
      case "bqkv": return [3 * d]
      case "wo": return [d, d]
      case "w1": return [d, f]
      case "b1": return [f]
      case "w2": return [f, d]
      default: throw makeTrainerError("unknown tensor \(name)")
      }
    }
  }

  private static func makeInitialTensor(
    name: String, shape: [Int], config: TrainerConfig, rng: inout SplitMix64
  )
    -> Tensor {
    let count = shape.reduce(1, *)
    if name.hasSuffix("_g") {
      return Tensor(name: name, shape: shape, repeating: 1)
    }
    if name.hasSuffix("_b") || name.hasPrefix("b") {
      return Tensor(name: name, shape: shape, repeating: 0)
    }
    let scale: Float
    if name.hasPrefix("l"), name.hasSuffix(".wo") || name.hasSuffix(".w2") {
      scale = 0.02 / sqrt(Float(max(1, config.layers)))
    } else {
      scale = 0.02
    }
    var data = [Float](repeating: 0, count: count)
    for index in data.indices {
      data[index] = rng.normal(scale: scale)
    }
    return Tensor(name: name, shape: shape, data: data)
  }

  private func param(_ name: String) -> Tensor {
    guard let tensor = params[name] else { preconditionFailure("missing parameter \(name)") }
    return tensor
  }

  private func gradTensor(_ name: String) -> Tensor {
    guard let tensor = grads[name] else { preconditionFailure("missing gradient \(name)") }
    return tensor
  }

  private func zeroGrads() {
    for tensor in grads.values {
      zeroFloatBuffer(&tensor.data)
    }
  }

  private func lnForward(
    input: [Float], gamma: [Float], beta: [Float],
    out: inout [Float], xhat: inout [Float], inv: inout [Float],
    rows: Int, dim: Int
  ) {
    for row in 0 ..< rows {
      let base = row * dim
      var mean: Double = 0
      for j in 0 ..< dim {
        mean += Double(input[base + j])
      }
      mean /= Double(dim)
      var variance: Double = 0
      for j in 0 ..< dim {
        let delta = Double(input[base + j]) - mean
        variance += delta * delta
      }
      variance /= Double(dim)
      let inverse = Float(1.0 / sqrt(variance + 1e-5))
      inv[row] = inverse
      for j in 0 ..< dim {
        let xh = (Float(Double(input[base + j]) - mean) * inverse)
        xhat[base + j] = xh
        out[base + j] = xh * gamma[j] + beta[j]
      }
    }
  }

  private func lnBackward(
    dy: [Float], xhat: [Float], inv: [Float], gamma: [Float],
    dx: inout [Float], dgamma: inout [Float], dbeta: inout [Float],
    rows: Int, dim: Int
  ) {
    for row in 0 ..< rows {
      let base = row * dim
      var meanDxHat: Double = 0
      var meanDxHatXHat: Double = 0
      for j in 0 ..< dim {
        let dxHat = Double(dy[base + j] * gamma[j])
        let xh = Double(xhat[base + j])
        meanDxHat += dxHat
        meanDxHatXHat += dxHat * xh
        dgamma[j] += dy[base + j] * Float(xh)
        dbeta[j] += dy[base + j]
      }
      meanDxHat /= Double(dim)
      meanDxHatXHat /= Double(dim)
      let inverse = inv[row]
      for j in 0 ..< dim {
        let dxHat = Double(dy[base + j] * gamma[j])
        let xh = Double(xhat[base + j])
        dx[base + j] = Float(Double(inverse) * (dxHat - meanDxHat - xh * meanDxHatXHat))
      }
    }
  }

  private func sumRows(
    _ source: [Float], rows: Int, cols: Int, into destination: inout [Float]
  ) {
    for j in 0 ..< cols {
      var sum: Float = 0
      for row in 0 ..< rows {
        sum += source[row * cols + j]
      }
      destination[j] = sum
    }
  }

  private func addBias(_ bias: [Float], into target: inout [Float], rows: Int, cols: Int) {
    for row in 0 ..< rows {
      let base = row * cols
      for j in 0 ..< cols {
        target[base + j] = bias[j]
      }
    }
  }

  private func addInPlace(_ source: [Float], into target: inout [Float], count: Int) {
    for index in 0 ..< count {
      target[index] += source[index]
    }
  }

  private func forward(x: [Int], y: [Int], mask: [Bool], batch: Int, time: Int) -> Double {
    let d = config.dim
    let f = config.ffn
    let heads = config.heads
    let hd = d / heads
    let ctx = config.ctx
    let vocab = config.vocabSize
    let layers = config.layers
    let N = batch * time

    let tokEmb = param("tok_emb").data
    let posEmb = param("pos_emb").data
    for row in 0 ..< N {
      let token = x[row]
      let position = row % time
      let tokBase = token * d
      let posBase = position * d
      let base = row * d
      for j in 0 ..< d {
        workspace.h[base + j] = tokEmb[tokBase + j] + posEmb[posBase + j]
      }
    }

    for layer in 0 ..< layers {
      let prefix = "l\(layer)."
      let cache = caches[layer]
      let ln1G = param(prefix + "ln1_g").data
      let ln1B = param(prefix + "ln1_b").data
      lnForward(
        input: workspace.h, gamma: ln1G, beta: ln1B,
        out: &cache.ln1Out, xhat: &cache.xhat1, inv: &cache.inv1,
        rows: N, dim: d
      )
      let wqkv = param(prefix + "wqkv").data
      let bqkv = param(prefix + "bqkv").data
      addBias(bqkv, into: &cache.qkv, rows: N, cols: 3 * d)
      sgemm(
        a: cache.ln1Out, leadA: d, transA: false,
        b: wqkv, leadB: 3 * d, transB: false,
        into: &cache.qkv, leadC: 3 * d,
        m: N, n: 3 * d, k: d, beta: 1.0
      )

      let attStride = ctx * ctx
      let scale = Float(1.0 / sqrt(Double(hd)))
      for b in 0 ..< batch {
        let batchBase = b * time * 3 * d
        for head in 0 ..< heads {
          let headIndex = b * heads + head
          let attOff = headIndex * attStride
          let qOff = batchBase + head * hd
          let kOff = batchBase + d + head * hd
          let vOff = batchBase + 2 * d + head * hd
          sgemm(
            a: cache.qkv, offsetA: qOff, leadA: 3 * d, transA: false,
            b: cache.qkv, offsetB: kOff, leadB: 3 * d, transB: true,
            into: &cache.attention, offsetC: attOff, leadC: time,
            m: time, n: time, k: hd, alpha: scale
          )
          cache.attention.withUnsafeMutableBufferPointer { buffer in
            guard let base = buffer.baseAddress?.advanced(by: attOff) else { return }
            for row in 0 ..< time {
              let rowPtr = base.advanced(by: row * time)
              let validCount = row + 1
              var maxScore = -Float.greatestFiniteMagnitude
              for col in 0 ..< validCount {
                let value = rowPtr[col]
                if value > maxScore { maxScore = value }
              }
              var count = Int32(validCount)
              var negMax = -maxScore
              vDSP_vsadd(rowPtr, 1, &negMax, rowPtr, 1, vDSP_Length(validCount))
              vvexpf(rowPtr, rowPtr, &count)
              var sum: Float = 0
              vDSP_sve(rowPtr, 1, &sum, vDSP_Length(validCount))
              var inverse = 1.0 / sum
              vDSP_vsmul(rowPtr, 1, &inverse, rowPtr, 1, vDSP_Length(validCount))
              if validCount < time {
                vDSP_vclr(rowPtr.advanced(by: validCount), 1, vDSP_Length(time - validCount))
              }
            }
          }
          sgemm(
            a: cache.attention, offsetA: attOff, leadA: time, transA: false,
            b: cache.qkv, offsetB: vOff, leadB: 3 * d, transB: false,
            into: &cache.attOut, offsetC: b * time * d + head * hd, leadC: d,
            m: time, n: hd, k: time
          )
        }
      }

      let wo = param(prefix + "wo").data
      let bo = param(prefix + "bo").data
      addBias(bo, into: &workspace.h2, rows: N, cols: d)
      sgemm(
        a: cache.attOut, leadA: d, transA: false,
        b: wo, leadB: d, transB: false,
        into: &workspace.h2, leadC: d,
        m: N, n: d, k: d, beta: 1.0
      )
      addInPlace(workspace.h, into: &workspace.h2, count: N * d)

      let ln2G = param(prefix + "ln2_g").data
      let ln2B = param(prefix + "ln2_b").data
      lnForward(
        input: workspace.h2, gamma: ln2G, beta: ln2B,
        out: &cache.ln2Out, xhat: &cache.xhat2, inv: &cache.inv2,
        rows: N, dim: d
      )
      let w1 = param(prefix + "w1").data
      let b1 = param(prefix + "b1").data
      addBias(b1, into: &cache.ff1, rows: N, cols: f)
      sgemm(
        a: cache.ln2Out, leadA: d, transA: false,
        b: w1, leadB: f, transB: false,
        into: &cache.ff1, leadC: f,
        m: N, n: f, k: d, beta: 1.0
      )
      let geluC: Float = 0.7978845608028654
      let geluK: Float = 0.044715
      for index in 0 ..< (N * f) {
        let x = cache.ff1[index]
        cache.ff2[index] = geluC * (x + geluK * x * x * x)
      }
      vectorTanhInPlace(&cache.ff2, count: N * f)
      for index in 0 ..< (N * f) {
        cache.ff2[index] = 0.5 * cache.ff1[index] * (1.0 + cache.ff2[index])
      }
      let w2 = param(prefix + "w2").data
      let b2 = param(prefix + "b2").data
      addBias(b2, into: &workspace.h, rows: N, cols: d)
      sgemm(
        a: cache.ff2, leadA: f, transA: false,
        b: w2, leadB: d, transB: false,
        into: &workspace.h, leadC: d,
        m: N, n: d, k: f, beta: 1.0
      )
      addInPlace(workspace.h2, into: &workspace.h, count: N * d)
    }

    let lnfG = param("lnf_g").data
    let lnfB = param("lnf_b").data
    lnForward(
      input: workspace.h, gamma: lnfG, beta: lnfB,
      out: &workspace.xnf, xhat: &workspace.xhatF, inv: &workspace.invF,
      rows: N, dim: d
    )
    let wout = param("wout").data
    let bout = param("bout").data
    addBias(bout, into: &workspace.logits, rows: N, cols: vocab)
    sgemm(
      a: workspace.xnf, leadA: d, transA: false,
      b: wout, leadB: vocab, transB: false,
      into: &workspace.logits, leadC: vocab,
      m: N, n: vocab, k: d, beta: 1.0
    )

    var maskedCount = 0
    for row in 0 ..< N where mask[row] {
      maskedCount += 1
    }
    let denominator = max(1, maskedCount)
    var loss = 0.0
    let vocabLength = vDSP_Length(vocab)
    var vocabCount = Int32(vocab)
    let scaleRow = Float(1.0 / Double(denominator))
    workspace.logits.withUnsafeBufferPointer { logitsBuffer in
      workspace.dlogits.withUnsafeMutableBufferPointer { dlogitsBuffer in
        guard let logitsBase = logitsBuffer.baseAddress,
              let dlogitsBase = dlogitsBuffer.baseAddress
        else { return }
        for row in 0 ..< N {
          let base = row * vocab
          let lptr = logitsBase.advanced(by: base)
          let dptr = dlogitsBase.advanced(by: base)
          if !mask[row] {
            vDSP_vclr(dptr, 1, vocabLength)
            continue
          }
          var maxLogit: Float = -Float.greatestFiniteMagnitude
          vDSP_maxv(lptr, 1, &maxLogit, vocabLength)
          var negMaxLogit = -maxLogit
          vDSP_vsadd(lptr, 1, &negMaxLogit, dptr, 1, vocabLength)
          vvexpf(dptr, dptr, &vocabCount)
          var sum: Float = 0
          vDSP_sve(dptr, 1, &sum, vocabLength)
          cblas_sscal(vocabCount, 1.0 / sum, dptr, 1)
          let target = y[row]
          let probability = max(dptr[target], 1e-30)
          loss += -log(Double(probability))
          dptr[target] -= 1
          cblas_sscal(vocabCount, scaleRow, dptr, 1)
        }
      }
    }
    return loss / Double(denominator)
  }

  private func backward(x: [Int], batch: Int, time: Int) {
    let d = config.dim
    let f = config.ffn
    let heads = config.heads
    let hd = d / heads
    let ctx = config.ctx
    let vocab = config.vocabSize
    let layers = config.layers
    let N = batch * time

    let wout = param("wout").data
    if let g = grads["wout"] {
      sgemm(
        a: workspace.xnf, leadA: d, transA: true,
        b: workspace.dlogits, leadB: vocab, transB: false,
        into: &g.data, leadC: vocab,
        m: d, n: vocab, k: N
      )
    }
    if let g = grads["bout"] {
      sumRows(workspace.dlogits, rows: N, cols: vocab, into: &g.data)
    }
    sgemm(
      a: workspace.dlogits, leadA: vocab, transA: false,
      b: wout, leadB: vocab, transB: true,
      into: &workspace.tmpD, leadC: d,
      m: N, n: d, k: vocab
    )
    guard let lnfG = params["lnf_g"], let lnfGGrad = grads["lnf_g"],
          let lnfBGrad = grads["lnf_b"]
    else { preconditionFailure("missing final layer norm") }
    lnBackward(
      dy: workspace.tmpD, xhat: workspace.xhatF, inv: workspace.invF,
      gamma: lnfG.data,
      dx: &workspace.dH, dgamma: &lnfGGrad.data, dbeta: &lnfBGrad.data,
      rows: N, dim: d
    )

    for layer in stride(from: layers - 1, through: 0, by: -1) {
      let prefix = "l\(layer)."
      let cache = caches[layer]

      // MLP branch.
      let w2 = param(prefix + "w2").data
      let w1 = param(prefix + "w1").data
      if let g = grads[prefix + "w2"] {
        sgemm(
          a: cache.ff2, leadA: f, transA: true,
          b: workspace.dH, leadB: d, transB: false,
          into: &g.data, leadC: d,
          m: f, n: d, k: N
        )
      }
      if let g = grads[prefix + "b2"] {
        sumRows(workspace.dH, rows: N, cols: d, into: &g.data)
      }
      sgemm(
        a: workspace.dH, leadA: d, transA: false,
        b: w2, leadB: d, transB: true,
        into: &workspace.tmpFF, leadC: f,
        m: N, n: f, k: d
      )
      let geluC: Float = 0.7978845608028654
      let geluK: Float = 0.044715
      for index in 0 ..< (N * f) {
        let x = cache.ff1[index]
        workspace.geluScratch[index] = geluC * (x + geluK * x * x * x)
      }
      vectorTanhInPlace(&workspace.geluScratch, count: N * f)
      for index in 0 ..< (N * f) {
        let x = cache.ff1[index]
        let t = workspace.geluScratch[index]
        let grad = 0.5 * (1.0 + t)
          + 0.5 * x * (1.0 - t * t) * geluC * (1.0 + 3.0 * geluK * x * x)
        workspace.tmpFF[index] *= grad
      }
      if let g = grads[prefix + "w1"] {
        sgemm(
          a: cache.ln2Out, leadA: d, transA: true,
          b: workspace.tmpFF, leadB: f, transB: false,
          into: &g.data, leadC: f,
          m: d, n: f, k: N
        )
      }
      if let g = grads[prefix + "b1"] {
        sumRows(workspace.tmpFF, rows: N, cols: f, into: &g.data)
      }
      sgemm(
        a: workspace.tmpFF, leadA: f, transA: false,
        b: w1, leadB: f, transB: true,
        into: &workspace.tmpD, leadC: d,
        m: N, n: d, k: f
      )
      guard let ln2G = params[prefix + "ln2_g"], let ln2GGrad = grads[prefix + "ln2_g"],
            let ln2BGrad = grads[prefix + "ln2_b"]
      else { preconditionFailure("missing layer norm 2") }
      lnBackward(
        dy: workspace.tmpD, xhat: cache.xhat2, inv: cache.inv2,
        gamma: ln2G.data,
        dx: &workspace.dH2, dgamma: &ln2GGrad.data, dbeta: &ln2BGrad.data,
        rows: N, dim: d
      )
      addInPlace(workspace.dH, into: &workspace.dH2, count: N * d)

      // Attention branch.
      if let g = grads[prefix + "wo"] {
        sgemm(
          a: cache.attOut, leadA: d, transA: true,
          b: workspace.dH2, leadB: d, transB: false,
          into: &g.data, leadC: d,
          m: d, n: d, k: N
        )
      }
      if let g = grads[prefix + "bo"] {
        sumRows(workspace.dH2, rows: N, cols: d, into: &g.data)
      }
      let wo = param(prefix + "wo").data
      sgemm(
        a: workspace.dH2, leadA: d, transA: false,
        b: wo, leadB: d, transB: true,
        into: &workspace.tmpD, leadC: d,
        m: N, n: d, k: d
      )

      let attStride = ctx * ctx
      let scale = Float(1.0 / sqrt(Double(hd)))
      for b in 0 ..< batch {
        let batchBase = b * time * 3 * d
        for head in 0 ..< heads {
          let headIndex = b * heads + head
          let attOff = headIndex * attStride
          let qOff = batchBase + head * hd
          let kOff = batchBase + d + head * hd
          let vOff = batchBase + 2 * d + head * hd
          sgemm(
            a: workspace.tmpD, offsetA: b * time * d + head * hd, leadA: d, transA: false,
            b: cache.qkv, offsetB: vOff, leadB: 3 * d, transB: true,
            into: &workspace.dAttention, offsetC: attOff, leadC: time,
            m: time, n: time, k: hd
          )
          for row in 0 ..< time {
            let rowBase = attOff + row * time
            var dot: Double = 0
            for col in 0 ..< time {
              dot += Double(workspace.dAttention[rowBase + col])
                * Double(cache.attention[rowBase + col])
            }
            for col in 0 ..< time {
              let att = cache.attention[rowBase + col]
              workspace.dScores[rowBase + col] = att
                * (workspace.dAttention[rowBase + col] - Float(dot))
            }
          }
          sgemm(
            a: workspace.dScores, offsetA: attOff, leadA: time, transA: false,
            b: cache.qkv, offsetB: kOff, leadB: 3 * d, transB: false,
            into: &workspace.dQKV, offsetC: b * time * 3 * d + head * hd, leadC: 3 * d,
            m: time, n: hd, k: time, alpha: scale
          )
          sgemm(
            a: workspace.dScores, offsetA: attOff, leadA: time, transA: true,
            b: cache.qkv, offsetB: qOff, leadB: 3 * d, transB: false,
            into: &workspace.dQKV, offsetC: batchBase + d + head * hd, leadC: 3 * d,
            m: time, n: hd, k: time, alpha: scale
          )
          sgemm(
            a: cache.attention, offsetA: attOff, leadA: time, transA: true,
            b: workspace.tmpD, offsetB: b * time * d + head * hd, leadB: d, transB: false,
            into: &workspace.dQKV, offsetC: batchBase + 2 * d + head * hd, leadC: 3 * d,
            m: time, n: hd, k: time
          )
        }
      }

      if let g = grads[prefix + "wqkv"] {
        sgemm(
          a: cache.ln1Out, leadA: d, transA: true,
          b: workspace.dQKV, leadB: 3 * d, transB: false,
          into: &g.data, leadC: 3 * d,
          m: d, n: 3 * d, k: N
        )
      }
      if let g = grads[prefix + "bqkv"] {
        sumRows(workspace.dQKV, rows: N, cols: 3 * d, into: &g.data)
      }
      sgemm(
        a: workspace.dQKV, leadA: 3 * d, transA: false,
        b: param(prefix + "wqkv").data, leadB: 3 * d, transB: true,
        into: &workspace.tmpD, leadC: d,
        m: N, n: d, k: 3 * d
      )
      guard let ln1G = params[prefix + "ln1_g"], let ln1GGrad = grads[prefix + "ln1_g"],
            let ln1BGrad = grads[prefix + "ln1_b"]
      else { preconditionFailure("missing layer norm 1") }
      lnBackward(
        dy: workspace.tmpD, xhat: cache.xhat1, inv: cache.inv1,
        gamma: ln1G.data,
        dx: &workspace.dH, dgamma: &ln1GGrad.data, dbeta: &ln1BGrad.data,
        rows: N, dim: d
      )
      addInPlace(workspace.dH2, into: &workspace.dH, count: N * d)
    }

    guard let tokGrad = grads["tok_emb"], let posGrad = grads["pos_emb"] else {
      preconditionFailure("missing embedding gradients")
    }
    for row in 0 ..< N {
      let token = x[row]
      let tokBase = token * d
      let rowBase = row * d
      for j in 0 ..< d {
        tokGrad.data[tokBase + j] += workspace.dH[rowBase + j]
      }
    }
    for b in 0 ..< batch {
      for t in 0 ..< time {
        let rowBase = (b * time + t) * d
        let posBase = t * d
        for j in 0 ..< d {
          posGrad.data[posBase + j] += workspace.dH[rowBase + j]
        }
      }
    }
  }
}
