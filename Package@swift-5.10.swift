// swift-tools-version: 5.10
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

#if os(macOS)
  let trainerProducts: [Product] = [
    .executable(
      name: "dotf-trainer",
      targets: ["DOTFTrainer"]
    ),
  ]
  let trainerTargets: [Target] = [
    .executableTarget(
      name: "DOTFTrainer"
    ),
  ]
#else
  let trainerProducts: [Product] = []
  let trainerTargets: [Target] = []
#endif

// Swift 5.10 對位版：不宣告平台、不包含測試目標，語言模式維持 Swift 5。
// 只支援 Swift 5.10.0 與 Swift 6.4+；6.0–6.3 由封堵檔攔下。
let package = Package(
  name: "DOTFSupport",
  platforms: nil,
  products: [
    .library(
      name: "DOTFSupport",
      type: .static,
      targets: ["DOTFSupport"]
    ),
    .executable(
      name: "reranker",
      targets: ["reranker"]
    ),
  ] + trainerProducts,
  targets: [
    .target(
      name: "DOTFSupport"
    ),
    .executableTarget(
      name: "reranker",
      dependencies: ["DOTFSupport"]
    ),
  ] + trainerTargets,
  swiftLanguageVersions: [.v5]
)
