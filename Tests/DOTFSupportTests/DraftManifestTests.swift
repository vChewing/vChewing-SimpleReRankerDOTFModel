// (c) 2026 and onwards The vChewing Project (LGPL v3.0 License or later).
// ====================
// This code is released under the SPDX-License-Identifier: `LGPL-3.0-or-later`.

@testable import DOTFSupport
import DOTFSupportMaterials4Tests
import Foundation
import Testing

// MARK: - DraftManifestTests

@Suite
struct DraftManifestTests {
  @Test
  func testDOTFDraftManifest() throws {
    let target = DOTFSupportTestsData.dotfModelURL.path
    let m = try buildDraftManifest(
      targetPath: target,
      baseDir: DOTFSupportTestsData.resourceRootURL.appendingPathComponent("tmp").path
    )
    #expect((m.schema) == "vchewing-rerank-v1")
    #expect((m.identifier) == "org.vchewing.rerank.dotf.draft")
    #expect((m.modelCRC32) == "19d7a866")
    #expect((m.model) == "../model/dotf.bin")
    #expect((m.scoreBase) == "log10")
  }

}
