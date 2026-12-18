// swift-tools-version: 6.4
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
  name: "DOTFSupport",
  platforms: [
    .macOS(.v12),
  ],
  products: [
    .library(
      name: "DOTFSupport",
      type: .dynamic,
      targets: ["DOTFSupport"]
    ),
    .library(
      name: "DOTFSupportMaterials4Tests",
      type: .dynamic,
      targets: ["DOTFSupportMaterials4Tests"]
    ),
    .executable(
      name: "reranker",
      targets: ["reranker"]
    ),
  ],
  targets: [
    .target(
      name: "DOTFSupport"
    ),
    .target(
      name: "DOTFSupportMaterials4Tests",
      resources: [
        .copy("Resources"),
      ]
    ),
    .executableTarget(
      name: "reranker",
      dependencies: ["DOTFSupport"]
    ),
    .testTarget(
      name: "DOTFSupportTests",
      dependencies: ["DOTFSupport", "DOTFSupportMaterials4Tests"]
    ),
  ],
  swiftLanguageModes: [.v6]
)
