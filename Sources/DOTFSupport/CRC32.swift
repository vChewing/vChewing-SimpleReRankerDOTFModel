// (c) 2026 and onwards The vChewing Project (LGPL v3.0 License or later).
// ====================
// This code is released under the SPDX-License-Identifier: `LGPL-3.0-or-later`.

import Foundation

/// Independent IEEE CRC32 implementation used by the DOTFSupport package.
enum CRC32 {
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
