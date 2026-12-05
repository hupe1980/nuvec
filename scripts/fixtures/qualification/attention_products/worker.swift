// SPDX-License-Identifier: MIT OR Apache-2.0
import Foundation
import Metal

struct Failure: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

let heads = 64, tile = 1024, width = 64, backing = 2048
let ops = ["score", "dq", "dk"]
let variants = ["wide", "compact"]

func operand(_ query: Bool, _ head: Int, _ row: Int, _ col: Int) -> Int {
    query ? 32 + (head * 3 + row * 5 + col * 7) % 17 : 35 + (head * 5 + row * 7 + col * 3) % 13
}
func ds(_ head: Int, _ row: Int, _ col: Int) -> Float {
    Float((head * 7 + row * 3 + col * 5) % 17 - 8) / 2147483648
}

func run() throws {
    guard CommandLine.arguments.count == 2, let device = MTLCreateSystemDefaultDevice(),
          let queue = device.makeCommandQueue() else { throw Failure("supply a metallib and an Apple GPU") }
    let lib = try device.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[1]))
    func buffer(_ bytes: Int) throws -> MTLBuffer {
        guard let b = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw Failure("cannot allocate \(bytes) bytes")
        }
        return b
    }
    func pair(_ query: Bool) throws -> [MTLBuffer] {
        let n = (query ? heads : heads / 2) * backing * width
        let wide = try buffer(n * 4), compact = try buffer(n * 2)
        let f = wide.contents().assumingMemoryBound(to: Float.self)
        let h = compact.contents().assumingMemoryBound(to: Float16.self)
        for i in 0..<n {
            let v = operand(query, i / (backing * width), i / width % backing, i % width)
            f[i] = Float(v)
            h[i] = Float16(v)
        }
        return [wide, compact]
    }
    let q = try pair(true), k = try pair(false), s = try buffer(heads * tile * tile * 4)
    let d = s.contents().assumingMemoryBound(to: Float.self)
    for i in 0..<(heads * tile * tile) { d[i] = ds(i / (tile * tile), i / tile % tile, i % tile) }
    let out = [try buffer(s.length), try buffer(s.length)]
    var pipelines: [String: MTLComputePipelineState] = [:]
    for op in ops {
        for v in variants {
            let name = op + "_" + v
            guard let f = lib.makeFunction(name: name) else { throw Failure("missing \(name)") }
            pipelines[name] = try device.makeComputePipelineState(function: f)
        }
    }

    func measure(_ op: String, _ v: Int) throws -> Double {
        guard let cb = queue.makeCommandBuffer(), let e = cb.makeComputeCommandEncoder(),
              let p = pipelines[op + "_" + variants[v]], p.threadExecutionWidth == 32 else {
            throw Failure("cannot encode expected SIMD width")
        }
        e.setComputePipelineState(p)
        e.setBuffer(op == "score" ? q[v] : s, offset: 0, index: 0)
        e.setBuffer(op == "dk" ? q[v] : k[v], offset: 0, index: 1)
        e.setBuffer(out[v], offset: 0, index: 2)
        e.dispatchThreadgroups(MTLSize(width: op == "score" ? 16 : 1, height: 16, depth: heads),
                               threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        e.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed, cb.gpuEndTime > cb.gpuStartTime else {
            throw Failure("incomplete command or invalid timestamp: \(String(describing: cb.error))")
        }
        return (cb.gpuEndTime - cb.gpuStartTime) * 1e6
    }

    var checks: [String: Any] = [:], trials: [[String: Any]] = []
    for op in ops {
        for v in 0..<2 { _ = try measure(op, v) }
        let cols = op == "score" ? tile : width
        let count = heads * tile * cols
        let equal = memcmp(out[0].contents(), out[1].contents(), count * 4) == 0
        var probes: [[String: Any]] = []
        for (h, row, col) in [(0, 0, 0), (1, 1, 3), (2, 1023, cols-1), (31, 513, 15),
                              (32, 63, 31), (47, 127, 17), (62, 3, 5), (63, 1023, cols-1)] {
            let index = (h * tile + row) * cols + col
            let values = out.map { Double($0.contents().assumingMemoryBound(to: Float.self)[index]) }
            probes.append(["at": [h,row,col], "values": values])
        }
        checks[op] = ["equal_elements": equal ? count : 0, "probes": probes]
    }
    for round in 0..<6 {
        for offset in 0..<3 {
            let op = ops[(round + offset) % 3]
            for position in 0..<2 {
                let v = (round + position) % 2
                let us = try measure(op, v)
                trials.append(["round": round + 1, "op": op, "variant": variants[v], "us": us])
            }
        }
    }
    let raw: [String: Any] = ["gpu":device.name, "checks":checks, "trials":trials]
    FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject:raw, options:[.sortedKeys]))
}
do { try run() } catch {
    FileHandle.standardError.write(Data("product measurement: \(error)\n".utf8))
    exit(1)
}
