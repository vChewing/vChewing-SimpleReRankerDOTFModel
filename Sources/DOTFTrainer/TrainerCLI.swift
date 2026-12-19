// (c) 2026 and onwards The vChewing Project (LGPL v3.0 License or later).
// ====================
// This code is released under the SPDX-License-Identifier: `LGPL-3.0-or-later`.

import Foundation

// MARK: - TrainerArguments

struct TrainerArguments {
  // MARK: Internal

  static let defaults = Self(
    corpusPath: "RawTexts/GenshinChronicle/sample-article-about-genshin-teyvat-story.txt",
    outDir: ".",
    modelRel: "model/dotf.bin",
    epochs: 1_500.0,
    batchSize: 16,
    dim: 96,
    layers: 2,
    heads: 4,
    ffn: 384,
    ctx: 64,
    minFreq: 1,
    maxChars: 0,
    learningRate: 3e-3,
    seed: 1_234,
    logEvery: 25,
    gradientCheck: false,
    lengthBucketed: false
  )

  var corpusPath: String
  var outDir: String
  var modelRel: String
  var epochs: Double
  var batchSize: Int
  var dim: Int
  var layers: Int
  var heads: Int
  var ffn: Int
  var ctx: Int
  var minFreq: Int
  var maxChars: Int
  var learningRate: Float
  var seed: UInt64
  var logEvery: Int
  var gradientCheck: Bool
  var lengthBucketed: Bool

  static func parse(_ rawArguments: [String]) throws -> Self {
    var result = defaults
    var index = 0
    while index < rawArguments.count {
      let argument = rawArguments[index]
      if argument == "--grad-check" {
        result.gradientCheck = true
        index += 1
        continue
      }
      if argument == "--length-bucketed" {
        result.lengthBucketed = true
        index += 1
        continue
      }
      guard argument.hasPrefix("--") else {
        throw makeTrainerError("unexpected argument \(argument)")
      }
      let pieces = argument.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
      let key = String(pieces[0])
      let value: String
      if pieces.count > 1 {
        value = String(pieces[1])
      } else {
        index += 1
        guard index < rawArguments.count else {
          throw makeTrainerError("missing value for \(key)")
        }
        value = rawArguments[index]
      }
      index += 1
      switch key {
      case "--corpus": result.corpusPath = value
      case "--out-dir": result.outDir = value
      case "--model-rel": result.modelRel = value
      case "--epochs":
        guard let parsed = Double(value) else {
          throw makeTrainerError("invalid --epochs \(value)")
        }
        result.epochs = parsed
      case "--batch-size":
        result.batchSize = try parseInt(value, key)
      case "--dim":
        result.dim = try parseInt(value, key)
      case "--layers":
        result.layers = try parseInt(value, key)
      case "--heads":
        result.heads = try parseInt(value, key)
      case "--ffn":
        result.ffn = try parseInt(value, key)
      case "--ctx":
        result.ctx = try parseInt(value, key)
      case "--min-freq":
        result.minFreq = try parseInt(value, key)
      case "--max-chars":
        result.maxChars = try parseInt(value, key)
      case "--lr":
        guard let parsed = Float(value) else {
          throw makeTrainerError("invalid --lr \(value)")
        }
        result.learningRate = parsed
      case "--seed":
        guard let parsed = UInt64(value) else {
          throw makeTrainerError("invalid --seed \(value)")
        }
        result.seed = parsed
      case "--log-every":
        result.logEvery = try parseInt(value, key)
      default:
        throw makeTrainerError("unknown option \(key)")
      }
    }
    guard result.epochs > 0, result.batchSize >= 1, result.dim >= 1, result.layers >= 1,
          result.heads >= 1, result.ffn >= 1, result.ctx >= 4, result.minFreq >= 1,
          result.maxChars >= 0, result.learningRate > 0, result.logEvery >= 1,
          result.dim % result.heads == 0, !result.corpusPath.isEmpty
    else {
      throw makeTrainerError("invalid training arguments")
    }
    return result
  }

  // MARK: Private

  private static func parseInt(_ value: String, _ key: String) throws -> Int {
    guard let parsed = Int(value) else {
      throw makeTrainerError("invalid \(key) \(value)")
    }
    return parsed
  }
}

func trainerUsageText() -> String {
  """
  usage: dotf-trainer [--corpus <file-or-dir>] [--out-dir <dir>] [--model-rel <path>]
                      [--epochs <number>] [--batch-size <n>] [--dim <n>] [--layers <n>]
                      [--heads <n>] [--ffn <n>] [--ctx <n>] [--min-freq <n>]
                      [--max-chars <n>] [--lr <number>] [--seed <n>] [--log-every <n>]
                      [--grad-check] [--length-bucketed]
  """
}

func printTrainerUsage() {
  logLine(trainerUsageText())
}

// MARK: - TrainerCLI

enum TrainerCLI {
  // MARK: Internal

  static func run(_ rawArguments: [String]) throws {
    if rawArguments.contains("--help") || rawArguments.contains("-h") {
      printTrainerUsage()
      return
    }
    let arguments: TrainerArguments
    do {
      arguments = try TrainerArguments.parse(rawArguments)
    } catch {
      FileHandle.standardError.write(Data("dotf-trainer: \(error.localizedDescription)\n".utf8))
      FileHandle.standardError.write(Data((trainerUsageText() + "\n").utf8))
      exit(2)
    }
    try train(arguments)
  }

  // MARK: Private

  private static func readCorpus(_ path: String) throws -> (lines: [String], files: [String]) {
    let manager = FileManager.default
    var isDirectory: ObjCBool = false
    guard manager.fileExists(atPath: path, isDirectory: &isDirectory) else {
      throw makeTrainerError("corpus path does not exist: \(path)")
    }
    let urls: [URL]
    if isDirectory.boolValue {
      var collected = [URL]()
      if let enumerator = manager.enumerator(
        at: URL(fileURLWithPath: path),
        includingPropertiesForKeys: [.isRegularFileKey],
        options: [.skipsHiddenFiles]
      ) {
        for case let fileURL as URL in enumerator {
          guard fileURL.pathExtension == "txt" else { continue }
          let values = try fileURL.resourceValues(forKeys: [.isRegularFileKey])
          if values.isRegularFile == true {
            collected.append(fileURL)
          }
        }
      }
      urls = collected.sorted { $0.path < $1.path }
    } else {
      urls = [URL(fileURLWithPath: path)]
    }
    guard !urls.isEmpty else {
      throw makeTrainerError("no .txt corpus files under \(path)")
    }
    var lines = [String]()
    var files = [String]()
    for url in urls {
      let text: String
      do {
        text = try String(contentsOf: url, encoding: .utf8)
      } catch {
        throw makeTrainerError("read \(url.path): \(error.localizedDescription)")
      }
      files.append(url.path)
      for rawLine in text.components(separatedBy: .newlines) {
        let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
        if line.isEmpty || line.hasPrefix("//") { continue }
        lines.append(line)
      }
    }
    guard !lines.isEmpty else {
      throw makeTrainerError("corpus is empty")
    }
    return (lines, files)
  }

  private static func buildVocab(
    lines: [String], minFreq: Int, maxChars: Int
  )
    -> [String] {
    var counts = [UInt32: Int]()
    for line in lines {
      for scalar in line.unicodeScalars {
        counts[scalar.value, default: 0] += 1
      }
    }
    var entries = counts.filter { $0.value >= minFreq }.map { ($0.key, $0.value) }
    entries.sort { lhs, rhs in
      if lhs.1 != rhs.1 { return lhs.1 > rhs.1 }
      return lhs.0 < rhs.0
    }
    let limit = maxChars > 0 ? min(maxChars, entries.count) : entries.count
    var chars = [String]()
    chars.reserveCapacity(limit)
    for entry in entries.prefix(limit) {
      if let scalar = UnicodeScalar(entry.0) {
        chars.append(String(scalar))
      }
    }
    return chars
  }

  private static func makeChunks(
    lines: [String], vocab: [UInt32: Int], ctx: Int
  )
    -> [[Int]] {
    var chunks = [[Int]]()
    for line in lines {
      var tokens = [Int]()
      tokens.reserveCapacity(line.unicodeScalars.count)
      for scalar in line.unicodeScalars {
        tokens.append(vocab[scalar.value] ?? 1)
      }
      var position = 0
      while position < tokens.count {
        let end = min(position + ctx - 1, tokens.count)
        let piece = Array(tokens[position ..< end])
        var chunk = [2]
        chunk.append(contentsOf: piece)
        chunks.append(chunk)
        if position + piece.count >= tokens.count { break }
        position += max(1, piece.count - 1)
      }
    }
    return chunks
  }

  private static func sampleIndices(
    chunkCount: Int, rng: inout SplitMix64, batchSize: Int
  )
    -> [Int] {
    var indices = [Int](repeating: 0, count: batchSize)
    for index in 0 ..< batchSize {
      indices[index] = rng.nextIndex(chunkCount)
    }
    return indices
  }

  private static func makeLengthBucketedBatches(
    chunks: [[Int]], batchSize: Int, rng: inout SplitMix64
  )
    -> [[Int]] {
    var order = Array(0 ..< chunks.count)
    order.sort { lhs, rhs in
      let leftLength = chunks[lhs].count
      let rightLength = chunks[rhs].count
      if leftLength != rightLength { return leftLength < rightLength }
      return lhs < rhs
    }
    var batches = [[Int]]()
    batches.reserveCapacity((chunks.count + batchSize - 1) / batchSize)
    var start = 0
    while start < order.count {
      let end = min(start + batchSize, order.count)
      batches.append(Array(order[start ..< end]))
      start = end
    }
    if batches.count > 1 {
      for index in stride(from: batches.count - 1, through: 1, by: -1) {
        let other = rng.nextIndex(index + 1)
        batches.swapAt(index, other)
      }
    }
    return batches
  }

  private static func makeBatch(
    chunks: [[Int]], indices: [Int]
  )
    -> (x: [Int], y: [Int], mask: [Bool], time: Int, count: Int) {
    let batchSize = indices.count
    var time = 0
    for picked in indices {
      time = max(time, chunks[picked].count)
    }
    let total = batchSize * time
    var x = [Int](repeating: 0, count: total)
    var y = [Int](repeating: 0, count: total)
    var mask = [Bool](repeating: false, count: total)
    for b in 0 ..< batchSize {
      let sequence = chunks[indices[b]]
      let base = b * time
      for (offset, token) in sequence.enumerated() {
        x[base + offset] = token
      }
      if sequence.count > 1 {
        for offset in 0 ..< (sequence.count - 1) {
          y[base + offset] = sequence[offset + 1]
        }
      }
      for offset in 0 ..< time {
        mask[base + offset] = y[base + offset] != 0
      }
    }
    return (x, y, mask, time, batchSize)
  }

  private static func train(_ arguments: TrainerArguments) throws {
    let start = Date()
    let corpus = try readCorpus(arguments.corpusPath)
    let chars = buildVocab(
      lines: corpus.lines, minFreq: arguments.minFreq, maxChars: arguments.maxChars
    )
    var vocab = [UInt32: Int]()
    for (index, string) in chars.enumerated() {
      if let scalar = string.unicodeScalars.first {
        vocab[scalar.value] = index + 3
      }
    }
    let config = TrainerConfig(
      layers: arguments.layers,
      heads: arguments.heads,
      dim: arguments.dim,
      ffn: arguments.ffn,
      ctx: arguments.ctx,
      chars: chars,
      specials: ["<pad>", "<unk>", "<bos>"],
      vocabSize: chars.count + 3
    )
    let chunks = makeChunks(lines: corpus.lines, vocab: vocab, ctx: arguments.ctx)
    let totalCharacters = corpus.lines.reduce(0) { $0 + $1.unicodeScalars.count }
    logLine(
      "corpus files: \(corpus.files.count), lines: \(corpus.lines.count), chars: \(totalCharacters)"
    )
    logLine("vocab: \(chars.count) chars (+3 specials), chunks: \(chunks.count)")

    let engine = try TrainerEngine(
      config: config, batchSize: arguments.batchSize, seed: arguments.seed
    )
    let parameterCount = engine.parameterCount
    logLine(
      "params: \(parameterCount) (\(String(format: "%.2f", Double(parameterCount * 4) / 1e6)) MB float32)"
    )
    logLine("batching: \(arguments.lengthBucketed ? "length-bucketed" : "random")")

    if arguments.gradientCheck {
      var checkRNG = SplitMix64(seed: arguments.seed &+ 7)
      let checkIndices = sampleIndices(
        chunkCount: chunks.count, rng: &checkRNG, batchSize: arguments.batchSize
      )
      let batch = makeBatch(chunks: chunks, indices: checkIndices)
      let check = try engine.gradientCheck(
        x: batch.x, y: batch.y, mask: batch.mask,
        batch: batch.count, time: batch.time,
        seed: arguments.seed &+ 11
      )
      logLine(
        "grad-check: checked \(check.checked), maxAbs \(String(format: "%.6f", check.maxAbsoluteError)), "
          + "maxRel \(String(format: "%.6f", check.maxRelativeError)), worst \(check.worst)"
      )
      return
    }

    let stepsPerEpoch = (chunks.count + arguments.batchSize - 1) / arguments.batchSize
    let totalSteps = max(1, Int(Double(stepsPerEpoch) * arguments.epochs))
    let warmup = min(50, max(0, totalSteps / 10))
    var rng = SplitMix64(seed: arguments.seed &+ 1)
    var bucketedBatches = [[Int]]()
    var bucketedIndex = 0
    let trainingStart = Date()

    for step in 1 ... totalSteps {
      let indices: [Int]
      if arguments.lengthBucketed {
        if bucketedIndex >= bucketedBatches.count {
          bucketedBatches = makeLengthBucketedBatches(
            chunks: chunks, batchSize: arguments.batchSize, rng: &rng
          )
          bucketedIndex = 0
        }
        indices = bucketedBatches[bucketedIndex]
        bucketedIndex += 1
      } else {
        indices = sampleIndices(
          chunkCount: chunks.count, rng: &rng, batchSize: arguments.batchSize
        )
      }
      let batch = makeBatch(chunks: chunks, indices: indices)
      let learningRate: Float
      if step <= warmup {
        learningRate = arguments.learningRate * Float(step) / Float(max(1, warmup))
      } else {
        let progress = Double(step - warmup) / Double(max(1, totalSteps - warmup))
        learningRate = arguments.learningRate
          * Float(0.1 + 0.9 * 0.5 * (1.0 + cos(Double.pi * progress)))
      }
      let (loss, gnorm) = try engine.step(
        x: batch.x, y: batch.y, mask: batch.mask,
        batch: batch.count, time: batch.time,
        step: step, learningRate: learningRate
      )
      if step == 1 || step % arguments.logEvery == 0 || step == totalSteps {
        let elapsed = Date().timeIntervalSince(trainingStart)
        logLine(
          "step \(step)/\(totalSteps) loss \(String(format: "%.4f", loss)) "
            + "lr \(String(format: "%.2e", learningRate)) "
            + "gnorm \(String(format: "%.2f", gnorm)) "
            + "elapsed \(String(format: "%.1f", elapsed))s"
        )
      }
    }

    let outURL = URL(fileURLWithPath: arguments.outDir)
    let modelURL = outURL.appendingPathComponent(arguments.modelRel)
    do {
      try FileManager.default.createDirectory(
        at: modelURL.deletingLastPathComponent(),
        withIntermediateDirectories: true,
        attributes: nil
      )
    } catch {
      throw makeTrainerError("create model directory: \(error.localizedDescription)")
    }
    let blob = try engine.writeModel(to: modelURL.path)
    let crc = TrainerCRC32.hex(data: blob)
    logLine("wrote \(modelURL.path) (\(blob.count) bytes, crc32 \(crc))")
    let manifestURL = outURL.appendingPathComponent("manifest.json")
    try updateManifest(
      at: manifestURL.path,
      modelRelativePath: arguments.modelRel,
      modelPath: modelURL.path,
      crc32: crc
    )
    let totalElapsed = Date().timeIntervalSince(start)
    logLine("done in \(String(format: "%.1f", totalElapsed))s")
  }
}
