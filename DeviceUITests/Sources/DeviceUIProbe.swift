//
//  DeviceUIProbe.swift
//  DeviceUITests
//
//  Executes device UI probe plans and captures accessibility trees, screenshots, and
//  network-control results.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import XCTest

private struct ProbePlan: Decodable {
    let viewerBundleID: String
    let mode: String
    let actions: [ProbeAction]?
    let network: NetworkControls?
    let expectedNetwork: RadioState?
}

private struct ElementSelector: Decodable {
    let type: String
    let identifier: String?
    let label: String?
    let index: Int?
}

private struct ProbeAction: Decodable {
    let operation: String
    let application: String?
    let element: ElementSelector?
    let value: String?
    let timeout: Double?
    let scale: Double?
    let velocity: Double?
    let from: [Double]?
    let to: [Double]?
    let arguments: [String]?
}

private struct NetworkControl: Decodable {
    let navigation: [ProbeAction]?
    let element: ElementSelector
}

private struct NetworkControls: Decodable {
    let airplane: NetworkControl
    let wifi: NetworkControl
}

private struct RadioState: Codable, Equatable {
    let airplane: Bool
    let wifi: Bool
}

private enum ProbeError: Error {
    case invalidPlan(String)
    case missingOrAmbiguousElement
    case unreadableSwitch
    case unexpectedRadioState
    case unavailableApplication
    case timedOut
}

/// All screenshots, AX trees and plans belong in local/private test results.
@MainActor
final class DeviceUIProbe: XCTestCase {
    private var plan: ProbePlan!

    func test_probe() throws {
        continueAfterFailure = false
        executionTimeAllowance = 1800
        guard let value = ProcessInfo.processInfo.environment["TS_UI_PROBE_PLAN"],
              let data = value.data(using: .utf8) else {
            throw ProbeError.invalidPlan("Supply a private plan through TS_UI_PROBE_PLAN")
        }
        plan = try JSONDecoder().decode(ProbePlan.self, from: data)
        guard !plan.viewerBundleID.isEmpty else { throw ProbeError.invalidPlan("Missing viewer bundle identifier") }
        switch plan.mode {
        case "observe", "actions":
            try execute(plan.actions ?? [])
            try capture("viewer", name: "viewer-final")
        case "inspect-network":
            let controls = try XCTUnwrap(plan.network)
            try attach(try readNetwork(controls), name: "network-observed")
            try capture("settings", name: "network-observation")
        case "offline":
            try offlineRun()
        case "restore-network":
            try restore(try XCTUnwrap(plan.expectedNetwork), controls: XCTUnwrap(plan.network))
            try capture("settings", name: "network-restoration")
        default:
            throw ProbeError.invalidPlan("Unknown probe mode")
        }
    }

    private func application(_ name: String) throws -> XCUIApplication {
        switch name {
        case "viewer": return XCUIApplication(bundleIdentifier: plan.viewerBundleID)
        case "settings": return XCUIApplication(bundleIdentifier: "com.apple.Preferences")
        case "springboard": return XCUIApplication(bundleIdentifier: "com.apple.springboard")
        default: throw ProbeError.invalidPlan("Unknown application scope")
        }
    }

    private func activate(_ scope: String) throws -> XCUIApplication {
        let app = try application(scope)
        if scope == "viewer", app.state == .notRunning {
            throw ProbeError.unavailableApplication
        }
        app.activate()
        return app
    }

    private func capture(_ scope: String, name: String) throws {
        let app = try activate(scope)
        let tree = XCTAttachment(string: app.debugDescription)
        tree.name = "private-ax-" + name
        tree.lifetime = .keepAlways
        add(tree)
        let screenshot = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        screenshot.name = "private-screen-" + name
        screenshot.lifetime = .keepAlways
        add(screenshot)
    }

    private func attach<T: Encodable>(_ value: T, name: String) throws {
        let data = try JSONEncoder().encode(value)
        let attachment = XCTAttachment(data: data, uniformTypeIdentifier: "public.json")
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }

    private func element(_ selector: ElementSelector, in app: XCUIApplication) throws -> XCUIElement {
        let type: XCUIElement.ElementType
        switch selector.type {
        case "button": type = .button
        case "switch": type = .switch
        case "cell": type = .cell
        case "staticText": type = .staticText
        case "slider": type = .slider
        case "scrollView": type = .scrollView
        case "collectionView": type = .collectionView
        case "other": type = .other
        default: throw ProbeError.invalidPlan("Use an observed AX element type")
        }
        guard (selector.identifier == nil) != (selector.label == nil) else {
            throw ProbeError.invalidPlan("Specify exactly one observed AX identifier or label")
        }
        var matches = app.descendants(matching: type)
        if let identifier = selector.identifier { matches = matches.matching(identifier: identifier) }
        if let label = selector.label { matches = matches.matching(NSPredicate(format: "label == %@", label)) }
        let count = matches.count
        let index = selector.index ?? 0
        guard count > 0, index >= 0, index < count, selector.index != nil || count == 1 else {
            throw ProbeError.missingOrAmbiguousElement
        }
        return matches.element(boundBy: index)
    }

    private func coordinate(_ values: [Double]?, of element: XCUIElement) throws -> XCUICoordinate {
        guard let values, values.count == 2, values.allSatisfy({ $0.isFinite && (0...1).contains($0) }) else {
            throw ProbeError.invalidPlan("Gesture endpoints must be normalized positions inside the observed element")
        }
        return element.coordinate(withNormalizedOffset: CGVector(dx: values[0], dy: values[1]))
    }

    private func execute(_ actions: [ProbeAction]) throws {
        for (index, action) in actions.enumerated() {
            let scope = action.application ?? "viewer"
            if action.operation == "home" {
                XCUIDevice.shared.press(.home)
                continue
            }
            if action.operation == "snapshot" {
                try capture(scope, name: "step-\(index)")
                continue
            }
            if action.operation == "launch" {
                let app = try application(scope)
                app.launchArguments = action.arguments ?? []
                app.launch()
                continue
            }
            let app = try activate(scope)
            if action.operation == "activate" { continue }
            let selector = try XCTUnwrap(action.element)
            if action.operation == "wait" {
                let expectation = XCTNSPredicateExpectation(predicate: NSPredicate { [self] _, _ in
                    guard let found = try? element(selector, in: app), found.exists else { return false }
                    return action.value.map { String(describing: found.value ?? "") == $0 } ?? true
                }, object: nil)
                guard XCTWaiter.wait(for: [expectation], timeout: action.timeout ?? 60) == .completed else {
                    try capture(scope, name: "wait-timeout")
                    throw ProbeError.timedOut
                }
                continue
            }
            let found = try element(selector, in: app)
            guard found.isHittable else { throw ProbeError.missingOrAmbiguousElement }
            switch action.operation {
            case "tap": found.tap()
            case "doubleTap": found.doubleTap()
            case "swipeUp": found.swipeUp()
            case "swipeDown": found.swipeDown()
            case "swipeLeft": found.swipeLeft()
            case "swipeRight": found.swipeRight()
            case "pinch":
                guard let scale = action.scale, scale.isFinite, scale > 0,
                      let velocity = action.velocity, velocity.isFinite, velocity != 0 else {
                    throw ProbeError.invalidPlan("Pinch requires scale and nonzero velocity")
                }
                found.pinch(withScale: scale, velocity: velocity)
            case "drag":
                try coordinate(action.from, of: found).press(forDuration: 0.1,
                    thenDragTo: coordinate(action.to, of: found))
            default: throw ProbeError.invalidPlan("Unknown UI operation")
            }
        }
    }

    private func switchElement(_ control: NetworkControl) throws -> XCUIElement {
        try execute(control.navigation ?? [])
        let app = try activate("settings")
        guard control.element.type == "switch" else { throw ProbeError.invalidPlan("Radio control must be an observed switch") }
        return try element(control.element, in: app)
    }

    private func switchState(_ control: NetworkControl) throws -> Bool {
        let value = try switchElement(control).value as? String
        guard value == "0" || value == "1" else { throw ProbeError.unreadableSwitch }
        return value == "1"
    }

    private func setSwitch(_ control: NetworkControl, to expected: Bool) throws {
        let found = try switchElement(control)
        guard let original = found.value as? String, original == "0" || original == "1" else {
            throw ProbeError.unreadableSwitch
        }
        if (original == "1") != expected {
            guard found.isHittable else { throw ProbeError.missingOrAmbiguousElement }
            found.tap()
        }
        let value = expected ? "1" : "0"
        let expectation = XCTNSPredicateExpectation(predicate: NSPredicate(format: "value == %@", value), object: found)
        guard XCTWaiter.wait(for: [expectation], timeout: 10) == .completed else { throw ProbeError.timedOut }
    }

    private func readNetwork(_ controls: NetworkControls) throws -> RadioState {
        RadioState(airplane: try switchState(controls.airplane), wifi: try switchState(controls.wifi))
    }

    private func restore(_ state: RadioState, controls: NetworkControls) throws {
        var error: Error?
        do { try setSwitch(controls.airplane, to: state.airplane) } catch let failure { error = failure }
        do { try setSwitch(controls.wifi, to: state.wifi) } catch let failure { error = error ?? failure }
        if let error { throw error }
        let restored = try readNetwork(controls)
        try attach(restored, name: "network-restored")
        guard restored == state else { throw ProbeError.unexpectedRadioState }
    }

    private func offlineRun() throws {
        let controls = try XCTUnwrap(plan.network)
        let expected = try XCTUnwrap(plan.expectedNetwork)
        let original = try readNetwork(controls)
        try attach(original, name: "network-before")
        guard original == expected else { throw ProbeError.unexpectedRadioState }
        defer {
            do { try restore(original, controls: controls) }
            catch { XCTFail("Radio restoration failed; use the saved private plan to restore immediately") }
        }
        try setSwitch(controls.airplane, to: true)
        try setSwitch(controls.wifi, to: false)
        let offline = try readNetwork(controls)
        try attach(offline, name: "network-offline")
        guard offline == RadioState(airplane: true, wifi: false) else { throw ProbeError.unexpectedRadioState }
        try capture("settings", name: "offline-settings")
        try execute(plan.actions ?? [])
        try capture("viewer", name: "offline-viewer-final")
    }
}
