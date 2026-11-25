//
//  LoopbackHTTPServer.swift
//  TotalSegmentatorMLXPipelineTests
//
//  A GET server on 127.0.0.1 for the downloader's tests: it serves `files` by path, honours a
//  single `Range: bytes=a-b`, answers one request per connection and records every request.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import Network

/// A GET server on 127.0.0.1 for the downloader's tests: it serves `files` by path, honours a single
/// `Range: bytes=a-b`, answers one request per connection and records every request.
final class LoopbackHTTPServer: @unchecked Sendable {
    struct Request: Equatable {
        let path: String
        let rangeStart: Int?
        /// Body bytes sent.
        let bytes: Int
    }

    private let listener: NWListener
    private let queue = DispatchQueue(label: "LoopbackHTTPServer")
    private let lock = NSLock()
    private var served: [Request] = []
    private var files: [String: Data]
    private var responsesPaused = false
    private var pendingResponses: [(NWConnection, Data)] = []
    /// Serves ranges as if the server ignored them.
    var ignoresRanges = false
    /// Emits one empty body, then resumes normal responses so a regression cannot loop forever.
    var emptiesFirstRange = false

    private(set) var port: UInt16 = 0

    init(files: [String: Data]) throws {
        self.files = files
        listener = try NWListener(using: .tcp, on: .any)
        listener.parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: .any)
        let ready = DispatchSemaphore(value: 0)
        listener.stateUpdateHandler = { [weak self] state in
            if case .ready = state {
                self?.port = self?.listener.port?.rawValue ?? 0
                ready.signal()
            }
        }
        listener.newConnectionHandler = { [weak self] connection in self?.handle(connection) }
        listener.start(queue: queue)
        _ = ready.wait(timeout: .now() + 5)
    }

    deinit { listener.cancel() }

    var baseURL: URL { URL(string: "http://127.0.0.1:\(port)/release/")! }

    var requests: [Request] { lock.withLock { served } }

    func replace(_ path: String, with data: Data) { lock.withLock { files[path] = data } }

    func pauseResponses() { queue.sync { responsesPaused = true } }

    func resumeResponses() {
        queue.async {
            self.responsesPaused = false
            let pending = self.pendingResponses
            self.pendingResponses.removeAll()
            for (connection, response) in pending { self.send(response, on: connection) }
        }
    }

    private func send(_ response: Data, on connection: NWConnection) {
        connection.send(content: response, completion: .contentProcessed { _ in connection.cancel() })
    }

    private func handle(_ connection: NWConnection) {
        connection.start(queue: queue)
        connection.receive(minimumIncompleteLength: 1, maximumLength: 16_384) { [weak self] data, _, _, _ in
            guard let self, let data, let text = String(data: data, encoding: .utf8) else {
                connection.cancel()
                return
            }
            let response = self.response(to: text)
            if self.responsesPaused {
                self.pendingResponses.append((connection, response))
            } else {
                self.send(response, on: connection)
            }
        }
    }

    private func response(to text: String) -> Data {
        let lines = text.components(separatedBy: "\r\n")
        let parts = lines.first?.split(separator: " ") ?? []
        guard parts.count >= 2, parts[0] == "GET" else { return Self.head(405, length: 0) }
        let path = String(parts[1].dropFirst("/release/".count))
        var range: (Int, Int)?
        if let header = lines.first(where: { $0.lowercased().hasPrefix("range: bytes=") }) {
            let bounds = header.dropFirst("range: bytes=".count).split(separator: "-").compactMap { Int($0) }
            if bounds.count == 2 { range = (bounds[0], bounds[1]) }
        }
        return lock.withLock {
            guard let body = files[path] else {
                served.append(Request(path: path, rangeStart: range?.0, bytes: 0))
                return Self.head(404, length: 0)
            }
            guard let (start, end) = range, !ignoresRanges else {
                if emptiesFirstRange {
                    emptiesFirstRange = false
                    served.append(Request(path: path, rangeStart: range?.0, bytes: 0))
                    return Self.head(200, length: 0)
                }
                served.append(Request(path: path, rangeStart: range?.0, bytes: body.count))
                return Self.head(200, length: body.count) + body
            }
            guard start < body.count else {
                served.append(Request(path: path, rangeStart: start, bytes: 0))
                return Self.head(416, length: 0)
            }
            let last = min(end, body.count - 1)
            if emptiesFirstRange {
                emptiesFirstRange = false
                served.append(Request(path: path, rangeStart: start, bytes: 0))
                return Self.head(206, length: 0, extra: "Content-Range: bytes \(start)-\(last)/\(body.count)\r\n")
            }
            let slice = body.subdata(in: start..<(last + 1))
            served.append(Request(path: path, rangeStart: start, bytes: slice.count))
            return Self.head(206, length: slice.count, extra: "Content-Range: bytes \(start)-\(last)/\(body.count)\r\n")
                + slice
        }
    }

    private static func head(_ status: Int, length: Int, extra: String = "") -> Data {
        Data("HTTP/1.1 \(status) X\r\nContent-Length: \(length)\r\n\(extra)Connection: close\r\n\r\n".utf8)
    }
}
