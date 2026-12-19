// (c) 2026 and onwards The vChewing Project (LGPL v3.0 License or later).
// ====================
// This code is released under the SPDX-License-Identifier: `LGPL-3.0-or-later`.

import Accelerate
import Foundation

// MARK: - TrainerError

struct TrainerError: LocalizedError {
  let message: String

  var errorDescription: String? { message }
}

func makeTrainerError(_ message: String) -> TrainerError {
  TrainerError(message: message)
}

// MARK: - Output helpers

func logLine(_ message: String) {
  FileHandle.standardOutput.write(Data((message + "\n").utf8))
}

// MARK: - SplitMix64

/// Deterministic PRNG for weight initialization and batch sampling.
struct SplitMix64 {
  // MARK: Lifecycle

  init(seed: UInt64) {
    self.state = seed
  }

  // MARK: Internal

  mutating func nextUInt64() -> UInt64 {
    state &+= 0x9E37_79B9_7F4A_7C15
    var z = state
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
  }

  /// Uniform integer in `0..< upperBound` (rejection sampling).
  mutating func nextIndex(_ upperBound: Int) -> Int {
    precondition(upperBound > 0)
    let bound = UInt64(upperBound)
    let threshold = (0 &- bound) % bound
    while true {
      let value = nextUInt64()
      if value >= threshold {
        return Int(value % bound)
      }
    }
  }

  mutating func nextUnitDouble() -> Double {
    Double(nextUInt64() >> 11) * (1.0 / 9_007_199_254_740_992.0)
  }

  mutating func normal(scale: Float) -> Float {
    let u1 = max(nextUnitDouble(), 1e-12)
    let u2 = nextUnitDouble()
    let value = sqrt(-2.0 * log(u1)) * cos(2.0 * Double.pi * u2)
    return Float(value) * scale
  }

  // MARK: Private

  private var state: UInt64
}

// MARK: - Accelerate helpers

/// Row-major GEMM wrapper around `cblas_sgemm`.
/// C = alpha * op(A) * op(B) + beta * C, with row-major leading dimensions.
func sgemm(
  a: [Float], offsetA: Int = 0, leadA: Int, transA: Bool,
  b: [Float], offsetB: Int = 0, leadB: Int, transB: Bool,
  into c: inout [Float], offsetC: Int = 0, leadC: Int,
  m: Int, n: Int, k: Int,
  alpha: Float = 1.0, beta: Float = 0.0
) {
  a.withUnsafeBufferPointer { aBuf in
    b.withUnsafeBufferPointer { bBuf in
      c.withUnsafeMutableBufferPointer { cBuf in
        guard let aBase = aBuf.baseAddress,
              let bBase = bBuf.baseAddress,
              let cBase = cBuf.baseAddress
        else { return }
        cblas_sgemm(
          CblasRowMajor,
          transA ? CblasTrans : CblasNoTrans,
          transB ? CblasTrans : CblasNoTrans,
          Int32(m), Int32(n), Int32(k), alpha,
          aBase.advanced(by: offsetA), Int32(leadA),
          bBase.advanced(by: offsetB), Int32(leadB),
          beta,
          cBase.advanced(by: offsetC), Int32(leadC)
        )
      }
    }
  }
}

/// Zeros a Float buffer using vDSP.
func zeroFloatBuffer(_ buffer: inout [Float]) {
  buffer.withUnsafeMutableBufferPointer { ptr in
    guard let base = ptr.baseAddress else { return }
    vDSP_vclr(base, 1, vDSP_Length(ptr.count))
  }
}

/// Sum of squares for gradient norm clipping.
func sumOfSquares(_ values: [Float]) -> Double {
  guard !values.isEmpty else { return 0 }
  var result: Float = 0
  values.withUnsafeBufferPointer { buffer in
    guard let base = buffer.baseAddress else { return }
    vDSP_svesq(base, 1, &result, vDSP_Length(buffer.count))
  }
  return Double(result)
}

func vectorTanhInPlace(_ values: inout [Float], count: Int) {
  guard count > 0 else { return }
  var n = Int32(count)
  values.withUnsafeMutableBufferPointer { buffer in
    guard let base = buffer.baseAddress else { return }
    vvtanhf(base, base, &n)
  }
}

func vectorSqrtInPlace(_ base: UnsafeMutablePointer<Float>, count: Int) {
  guard count > 0 else { return }
  var n = Int32(count)
  vvsqrtf(base, base, &n)
}

// MARK: - TrainerConfig

struct TrainerConfig: Codable, Equatable {
  enum CodingKeys: String, CodingKey {
    case layers, heads, dim, ffn, ctx, chars, specials
    case vocabSize = "vocab_size"
  }

  var layers: Int
  var heads: Int
  var dim: Int
  var ffn: Int
  var ctx: Int
  var chars: [String]
  var specials: [String]
  var vocabSize: Int
}

// MARK: - Tensor

final class Tensor {
  // MARK: Lifecycle

  init(name: String, shape: [Int], data: [Float]) {
    self.name = name
    self.shape = shape
    self.data = data
  }

  convenience init(name: String, shape: [Int], repeating value: Float) {
    let count = shape.reduce(1, *)
    self.init(name: name, shape: shape, data: [Float](repeating: value, count: count))
  }

  // MARK: Internal

  let name: String
  let shape: [Int]
  var data: [Float]

  var count: Int { data.count }
  var isMatrix: Bool { shape.count == 2 }
}

func layerTensorNames(_ index: Int) -> [String] {
  [
    "l\(index).ln1_g", "l\(index).ln1_b", "l\(index).wqkv", "l\(index).bqkv",
    "l\(index).wo", "l\(index).bo", "l\(index).ln2_g", "l\(index).ln2_b",
    "l\(index).w1", "l\(index).b1", "l\(index).w2", "l\(index).b2",
  ]
}

func allTensorNames(_ config: TrainerConfig) -> [String] {
  var names = ["tok_emb", "pos_emb", "lnf_g", "lnf_b", "wout", "bout"]
  for index in 0 ..< config.layers {
    names.append(contentsOf: layerTensorNames(index))
  }
  return names
}

// MARK: - DOTFTensorInfo

private struct DOTFTensorInfo: Codable {
  var name: String
  var shape: [Int]
  var offset: Int
}

// MARK: - DOTFHeader

private struct DOTFHeader: Codable {
  var format: String
  var config: TrainerConfig
  var tensors: [DOTFTensorInfo]
}

// MARK: - TrainerCRC32

enum TrainerCRC32 {
  // MARK: Internal

  static func checksum(data: Data) -> UInt32 {
    var crc: UInt32 = 0xFFFF_FFFF
    for byte in data {
      crc = table[Int((crc ^ UInt32(byte)) & 0xFF)] ^ (crc >> 8)
    }
    return crc ^ 0xFFFF_FFFF
  }

  static func hex(data: Data) -> String {
    String(format: "%08x", checksum(data: data))
  }

  // MARK: Private

  private static let table: [UInt32] = {
    var table = [UInt32](repeating: 0, count: 256)
    for i in 0 ..< 256 {
      var c = UInt32(i)
      for _ in 0 ..< 8 {
        c = (c & 1) != 0 ? (0xEDB8_8320 ^ (c >> 1)) : (c >> 1)
      }
      table[i] = c
    }
    return table
  }()
}

func saveDOTFModel(
  path: String,
  params: [String: Tensor],
  config: TrainerConfig
) throws
  -> Data {
  var payload = Data()
  var infos = [DOTFTensorInfo]()
  for name in allTensorNames(config) {
    guard let tensor = params[name] else {
      throw makeTrainerError("missing tensor \(name)")
    }
    let offset = payload.count
    tensor.data.withUnsafeBufferPointer { buffer in
      payload.append(Data(buffer: buffer))
    }
    infos.append(DOTFTensorInfo(name: name, shape: tensor.shape, offset: offset))
  }

  let header = DOTFHeader(format: "dotf-v1", config: config, tensors: infos)
  let encoder = JSONEncoder()
  encoder.outputFormatting = [.sortedKeys]
  let headerData: Data
  do {
    headerData = try encoder.encode(header)
  } catch {
    throw makeTrainerError("model header encode: \(error.localizedDescription)")
  }
  guard headerData.count <= Int(UInt32.max) else {
    throw makeTrainerError("model header too large")
  }

  var blob = Data("DOTF0001".utf8)
  var headerLength = UInt32(headerData.count).littleEndian
  withUnsafeBytes(of: &headerLength) { bytes in
    blob.append(contentsOf: bytes)
  }
  blob.append(headerData)
  blob.append(payload)
  do {
    try blob.write(to: URL(fileURLWithPath: path))
  } catch {
    throw makeTrainerError("write \(path): \(error.localizedDescription)")
  }
  return blob
}

func updateManifest(
  at manifestPath: String,
  modelRelativePath: String,
  modelPath: String,
  crc32: String
) throws {
  let manager = FileManager.default
  guard manager.fileExists(atPath: manifestPath) else {
    logLine(
      "no manifest at \(manifestPath); run `reranker --write-draft-manifest \(modelPath) --output \(manifestPath)` to create one, then calibrate its policy values"
    )
    return
  }
  let data: Data
  do {
    data = try Data(contentsOf: URL(fileURLWithPath: manifestPath))
  } catch {
    throw makeTrainerError("read \(manifestPath): \(error.localizedDescription)")
  }
  let parsed: Any
  do {
    parsed = try JSONSerialization.jsonObject(with: data)
  } catch {
    throw makeTrainerError("existing manifest is not valid JSON: \(manifestPath)")
  }
  guard var object = parsed as? [String: Any] else {
    throw makeTrainerError("existing manifest is not a JSON object: \(manifestPath)")
  }
  object["model"] = modelRelativePath
  object["model_crc32"] = crc32
  let output: Data
  do {
    output = try JSONSerialization.data(
      withJSONObject: object,
      options: [.prettyPrinted]
    )
  } catch {
    throw makeTrainerError("encode manifest: \(error.localizedDescription)")
  }
  var terminated = output
  terminated.append(0x0A)
  do {
    try terminated.write(to: URL(fileURLWithPath: manifestPath))
  } catch {
    throw makeTrainerError("write \(manifestPath): \(error.localizedDescription)")
  }
  logLine("updated \(manifestPath) (model and model_crc32 only)")
}
