import AppKit
import ApplicationServices
import CoreGraphics
import Foundation
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers
import Vision

struct WindowRecord: Codable {
    let id: Int
    let pid: Int
    let owner: String
    let title: String
    let x: Double
    let y: Double
    let width: Double
    let height: Double
    let backend: String?
}

struct OcrItem: Codable {
    let text: String
    let confidence: Float
    let bbox: [Double]
}

struct HumanInputRecord: Codable {
    let idle_seconds: Double
    let game_click_idle_seconds: Double
    let cursor_x: Double
    let cursor_y: Double
    let cursor_in_surface: Bool
    let frontmost_is_target: Bool
    let surface_occluded: Bool
    let mouse_buttons_down: Int
}

struct CaptureResult: Codable {
    let ok: Bool
    let backend: String
    let window: WindowRecord?
    let image_path: String
    let pixel_width: Int
    let pixel_height: Int
    let ocr: [OcrItem]?
    let human: HumanInputRecord?
    let error: String?
}

struct ClickResponse: Codable {
    let ok: Bool
    let aborted_human: Bool
    let occluded: Bool
    let mode: String
    let x: Double
    let y: Double
}

struct PermissionStatus: Codable {
    let screen_capture: Bool
    let accessibility: Bool
}

struct RpcCommand: Codable {
    let cmd: String
    let window_id: Int?
    let query: String?
    let out: String?
    let image: String?
    let max_width: Int?
    let with_ocr: Bool?
    let fast_ocr: Bool?
    let format: String?
    let x: Double?
    let y: Double?
    let pid: Int?
    let activate: Bool?
    let double_click: Bool?
    let restore_cursor: Bool?
    let abort_human_within: Double?
    let hold_ms: Int?
    let move_steps: Int?
    let background_only: Bool?
    let prompt: Bool?
}

func printJSONLine<T: Encodable>(_ value: T) {
    let encoder = JSONEncoder()
    if let data = try? encoder.encode(value),
       let text = String(data: data, encoding: .utf8) {
        print(text)
        fflush(stdout)
    }
}

func checkPermissions(prompt: Bool) -> PermissionStatus {
    var screenOk = CGPreflightScreenCaptureAccess()
    if !screenOk && prompt {
        screenOk = CGRequestScreenCaptureAccess()
    }
    let opts: NSDictionary = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as NSString: prompt]
    let axOk = AXIsProcessTrustedWithOptions(opts)
    return PermissionStatus(screen_capture: screenOk, accessibility: axOk)
}

func listWindowsCG() -> [WindowRecord] {
    var records: [WindowRecord] = []
    guard let infoList = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else {
        return records
    }
    for item in infoList {
        let layer = item[kCGWindowLayer as String] as? Int ?? -1
        if layer != 0 { continue }
        let alpha = (item[kCGWindowAlpha as String] as? NSNumber)?.doubleValue ?? 1.0
        if alpha <= 0.05 { continue }
        let id = item[kCGWindowNumber as String] as? Int ?? 0
        let pid = item[kCGWindowOwnerPID as String] as? Int ?? 0
        let owner = item[kCGWindowOwnerName as String] as? String ?? ""
        let title = item[kCGWindowName as String] as? String ?? ""
        guard let bounds = item[kCGWindowBounds as String] as? [String: Any] else { continue }
        let x = (bounds["X"] as? NSNumber)?.doubleValue ?? 0
        let y = (bounds["Y"] as? NSNumber)?.doubleValue ?? 0
        let w = (bounds["Width"] as? NSNumber)?.doubleValue ?? 0
        let h = (bounds["Height"] as? NSNumber)?.doubleValue ?? 0
        if w < 120 || h < 120 { continue }
        records.append(WindowRecord(id: id, pid: pid, owner: owner, title: title, x: x, y: y, width: w, height: h, backend: "CoreGraphics"))
    }
    return records
}

func findWindow(windowId: Int?, query: String?, windows preloaded: [WindowRecord]? = nil) -> WindowRecord? {
    let windows = preloaded ?? listWindowsCG()
    if let wid = windowId {
        if let exact = windows.first(where: { $0.id == wid }) {
            return exact
        }
    }
    if let q = query?.lowercased(), !q.isEmpty {
        let matches = windows.filter {
            $0.title.lowercased().contains(q) || $0.owner.lowercased().contains(q)
        }
        return matches.max(by: { ($0.width * $0.height) < ($1.width * $1.height) })
    }
    return nil
}

func isPointOccludedByOtherWindow(x: Double, y: Double, targetWin: WindowRecord?, windows: [WindowRecord]) -> Bool {
    guard let win = targetWin else { return false }
    for w in windows {
        if w.id == win.id {
            return false
        }
        if w.pid == win.pid {
            continue
        }
        if x >= w.x && x <= (w.x + w.width) && y >= w.y && y <= (w.y + w.height) {
            return true
        }
    }
    return false
}

/// Hardware human-activity & explicit game-click tracker.
/// Separating `game_click_idle_seconds` from global `idle_seconds` allows the user to freely
/// type and browse in other Mac apps while ONLY triggering human takeover when they explicitly click the game window!
final class HumanActivityMonitor {
    private var initialized: Bool = false
    private var lastGlobalHumanTime: Double = CFAbsoluteTimeGetCurrent() - 30.0
    private var lastGameClickHumanTime: Double = CFAbsoluteTimeGetCurrent() - 600.0
    private var lastBotTime: Double = 0.0
    private var lastObservedCursor: CGPoint? = nil

    init() {}

    private func ensureInitialized() {
        if initialized { return }
        initialized = true
        let now = CFAbsoluteTimeGetCurrent()
        self.lastGlobalHumanTime = now - 30.0
        self.lastGameClickHumanTime = now - 600.0
        self.lastObservedCursor = CGEvent(source: nil)?.location
    }

    func markBotEventStart() {
        lastBotTime = CFAbsoluteTimeGetCurrent()
    }

    func markBotEventEnd(expectedCursor: CGPoint?) {
        lastBotTime = CFAbsoluteTimeGetCurrent()
        if let exp = expectedCursor {
            lastObservedCursor = exp
        }
    }

    func poll(targetWin: WindowRecord?, windows preloaded: [WindowRecord]? = nil) -> HumanInputRecord {
        let wins = preloaded ?? listWindowsCG()
        if wins.isEmpty {
            return HumanInputRecord(
                idle_seconds: 999.0,
                game_click_idle_seconds: 999.0,
                cursor_x: 0.0,
                cursor_y: 0.0,
                cursor_in_surface: false,
                frontmost_is_target: true,
                surface_occluded: false,
                mouse_buttons_down: 0
            )
        }
        ensureInitialized()
        let now = CFAbsoluteTimeGetCurrent()
        let cur = CGEvent(source: nil)?.location ?? .zero
        let sinceBot = now - lastBotTime

        var btnMask = 0
        if CGEventSource.buttonState(.hidSystemState, button: .left) { btnMask |= 1 }
        if CGEventSource.buttonState(.hidSystemState, button: .right) { btnMask |= 2 }
        if CGEventSource.buttonState(.hidSystemState, button: .center) { btnMask |= 4 }

        var cursorInSurface = false
        var frontmostIsTarget = true
        var surfaceOccluded = false

        if let win = targetWin {
            cursorInSurface = (
                cur.x >= win.x && cur.x <= (win.x + win.width) &&
                cur.y >= win.y && cur.y <= (win.y + win.height)
            )
            if let firstNormal = wins.first(where: { $0.width >= 200 && $0.height >= 150 }) {
                frontmostIsTarget = (firstNormal.pid == win.pid)
            }
            let coreX1 = win.x + 0.12 * win.width
            let coreY1 = win.y + 0.12 * win.height
            let coreX2 = win.x + 0.88 * win.width
            let coreY2 = win.y + 0.90 * win.height
            let coreArea = max(1.0, (coreX2 - coreX1) * (coreY2 - coreY1))

            for w in wins {
                if w.id == win.id { break }
                if w.pid == win.pid { continue }
                let ix1 = max(coreX1, w.x)
                let iy1 = max(coreY1, w.y)
                let ix2 = min(coreX2, w.x + w.width)
                let iy2 = min(coreY2, w.y + w.height)
                if ix2 > ix1 && iy2 > iy1 {
                    if ((ix2 - ix1) * (iy2 - iy1)) / coreArea > 0.12 {
                        surfaceOccluded = true
                        break
                    }
                }
            }
        }

        // Check if cursor sits on an UNOCCLUDED part of the game window (so clicking an overlapping Chrome window on top of the game does NOT count as clicking the game!)
        let cursorDirectlyOnGame = cursorInSurface && !isPointOccludedByOtherWindow(x: Double(cur.x), y: Double(cur.y), targetWin: targetWin, windows: wins)

        // 1. Track explicit human clicks/drags strictly ON the game window!
        if sinceBot > 0.12 {
            if btnMask != 0 && cursorDirectlyOnGame {
                lastGameClickHumanTime = now
                lastGlobalHumanTime = now
            } else if cursorDirectlyOnGame {
                let clickIdle = min(
                    CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType: .leftMouseDown),
                    CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType: .rightMouseDown),
                    CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType: .leftMouseDragged)
                )
                if clickIdle >= 0 {
                    let evtTime = now - clickIdle
                    if evtTime > (lastBotTime + 0.18) && evtTime > lastGameClickHumanTime {
                        lastGameClickHumanTime = evtTime
                        lastGlobalHumanTime = max(lastGlobalHumanTime, evtTime)
                    }
                }
            }
        }

        // 2. Track general Mac activity separately (for cursor-borrow politeness only)
        if let prev = lastObservedCursor {
            if hypot(cur.x - prev.x, cur.y - prev.y) > 4.0 && sinceBot > 0.08 {
                lastGlobalHumanTime = now
            }
        }
        lastObservedCursor = cur

        let nonBotIdle = min(
            CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType: .keyDown),
            CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType: .scrollWheel)
        )
        if nonBotIdle >= 0 && (now - nonBotIdle) > lastGlobalHumanTime {
            lastGlobalHumanTime = now - nonBotIdle
        }

        return HumanInputRecord(
            idle_seconds: max(0.0, now - lastGlobalHumanTime),
            game_click_idle_seconds: max(0.0, now - lastGameClickHumanTime),
            cursor_x: Double(cur.x),
            cursor_y: Double(cur.y),
            cursor_in_surface: cursorInSurface,
            frontmost_is_target: frontmostIsTarget,
            surface_occluded: surfaceOccluded,
            mouse_buttons_down: btnMask
        )
    }
}

func saveCGImage(_ cgImage: CGImage, to outPath: String, format: String = "jpeg") -> Bool {
    let url = URL(fileURLWithPath: outPath) as CFURL
    let useJpeg = (format.lowercased() == "jpeg" || format.lowercased() == "jpg" || outPath.lowercased().hasSuffix(".jpg") || outPath.lowercased().hasSuffix(".jpeg"))
    let uti = (useJpeg ? UTType.jpeg.identifier : UTType.png.identifier) as CFString
    guard let dest = CGImageDestinationCreateWithURL(url, uti, 1, nil) else {
        return false
    }
    if useJpeg {
        let opts: NSDictionary = [kCGImageDestinationLossyCompressionQuality: 0.92]
        CGImageDestinationAddImage(dest, cgImage, opts)
    } else {
        CGImageDestinationAddImage(dest, cgImage, nil)
    }
    return CGImageDestinationFinalize(dest)
}

func runOCROnCGImage(_ cgImg: CGImage, fast: Bool = false) -> [OcrItem] {
    var items: [OcrItem] = []
    let request = VNRecognizeTextRequest { req, _ in
        guard let results = req.results as? [VNRecognizedTextObservation] else { return }
        for obs in results {
            guard let top = obs.topCandidates(1).first else { continue }
            let box = obs.boundingBox
            let x1 = Double(box.minX)
            let y1 = Double(1.0 - box.maxY)
            let x2 = Double(box.maxX)
            let y2 = Double(1.0 - box.minY)
            items.append(OcrItem(text: top.string, confidence: top.confidence, bbox: [x1, y1, x2, y2]))
        }
    }
    request.recognitionLevel = fast ? .fast : .accurate
    request.recognitionLanguages = ["zh-Hans", "en-US"]
    request.usesLanguageCorrection = false

    let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
    try? handler.perform([request])
    return items
}

func runOCR(imagePath: String, fast: Bool = false) -> [OcrItem] {
    let url = URL(fileURLWithPath: imagePath)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cgImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        return []
    }
    return runOCROnCGImage(cgImg, fast: fast)
}

@available(macOS 14.0, *)
final class FastScreenCaptureCache {
    private var cachedWindowId: Int = -1
    private var cachedSCWindow: SCWindow? = nil
    private var lastRefreshTime: Double = 0.0

    private func resolveSCWindow(windowId: Int, forceRefresh: Bool) async throws -> SCWindow? {
        let now = CFAbsoluteTimeGetCurrent()
        if !forceRefresh,
           cachedWindowId == windowId,
           let w = cachedSCWindow,
           (now - lastRefreshTime) < 4.0 {
            return w
        }
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        guard let scWin = content.windows.first(where: { Int($0.windowID) == windowId }) else {
            cachedSCWindow = nil
            return nil
        }
        cachedWindowId = windowId
        cachedSCWindow = scWin
        lastRefreshTime = now
        return scWin
    }

    func captureCGImage(win: WindowRecord, maxWidth: Int) -> CGImage? {
        for attempt in 0...1 {
            let sem = DispatchSemaphore(value: 0)
            var captured: CGImage? = nil
            let force = (attempt > 0)
            Task {
                do {
                    if let scWin = try await self.resolveSCWindow(windowId: win.id, forceRefresh: force) {
                        let filter = SCContentFilter(desktopIndependentWindow: scWin)
                        let config = SCStreamConfiguration()
                        let nativeScale = Double(filter.pointPixelScale)
                        let baseW = max(1.0, Double(win.width))
                        let baseH = max(1.0, Double(win.height))
                        let capW = maxWidth > 0 ? Double(maxWidth) : (baseW * nativeScale)
                        let effScale = min(nativeScale, capW / baseW)
                        config.width = max(1, Int((baseW * effScale).rounded()))
                        config.height = max(1, Int((baseH * effScale).rounded()))
                        config.showsCursor = false
                        config.ignoreShadowsSingleWindow = true
                        captured = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
                    }
                } catch {
                    self.cachedSCWindow = nil
                }
                sem.signal()
            }
            _ = sem.wait(timeout: .now() + 2.0)
            if let img = captured {
                return img
            }
        }
        return nil
    }
}

func captureWindowCombined(
    windowId: Int?,
    query: String?,
    outPath: String,
    maxWidth: Int = 1360,
    withOCR: Bool = false,
    fastOCR: Bool = false,
    format: String = "jpeg",
    scCache: AnyObject? = nil,
    humanMonitor: HumanActivityMonitor? = nil
) -> CaptureResult {
    let allWindows = listWindowsCG()
    guard let win = findWindow(windowId: windowId, query: query, windows: allWindows) else {
        return CaptureResult(
            ok: false,
            backend: "none",
            window: nil,
            image_path: outPath,
            pixel_width: 0,
            pixel_height: 0,
            ocr: nil,
            human: humanMonitor?.poll(targetWin: nil, windows: allWindows),
            error: "Window not found. Check Screen Recording permission or window query."
        )
    }

    let humanState = humanMonitor?.poll(targetWin: win, windows: allWindows)

    if #available(macOS 14.0, *) {
        let cache = (scCache as? FastScreenCaptureCache) ?? FastScreenCaptureCache()
        if let cgImg = cache.captureCGImage(win: win, maxWidth: maxWidth) {
            let ocrRes = withOCR ? runOCROnCGImage(cgImg, fast: fastOCR) : nil
            if saveCGImage(cgImg, to: outPath, format: format) {
                return CaptureResult(
                    ok: true,
                    backend: "ScreenCaptureKit",
                    window: win,
                    image_path: outPath,
                    pixel_width: cgImg.width,
                    pixel_height: cgImg.height,
                    ocr: ocrRes,
                    human: humanState,
                    error: nil
                )
            }
        }
    }

    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
    proc.arguments = ["-x", "-o", "-l", String(win.id), outPath]
    do {
        try proc.run()
        proc.waitUntilExit()
    } catch {
        return CaptureResult(ok: false, backend: "screencapture", window: win, image_path: outPath, pixel_width: 0, pixel_height: 0, ocr: nil, human: humanState, error: "Failed to invoke screencapture: \(error)")
    }

    let url = URL(fileURLWithPath: outPath)
    guard proc.terminationStatus == 0,
          let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cgImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        return CaptureResult(
            ok: false,
            backend: "screencapture",
            window: win,
            image_path: outPath,
            pixel_width: 0,
            pixel_height: 0,
            ocr: nil,
            human: humanState,
            error: "Capture failed (status \(proc.terminationStatus)). Grant Screen Recording permission."
        )
    }

    let ocrRes = withOCR ? runOCROnCGImage(cgImg, fast: fastOCR) : nil
    return CaptureResult(
        ok: true,
        backend: "screencapture",
        window: win,
        image_path: outPath,
        pixel_width: cgImg.width,
        pixel_height: cgImg.height,
        ocr: ocrRes,
        human: humanState,
        error: nil
    )
}

func performClick(
    x: Double,
    y: Double,
    windowId: Int?,
    pid: Int?,
    activate: Bool,
    doubleClick: Bool,
    restoreCursor: Bool,
    abortHumanWithin: Double,
    holdMs: Int = 46,
    moveSteps: Int = 3,
    backgroundOnly: Bool = false,
    humanMonitor: HumanActivityMonitor?
) -> ClickResponse {
    let wins = listWindowsCG()
    let targetWin = (windowId != nil) ? wins.first(where: { $0.id == windowId! }) : wins.first(where: { $0.pid == (pid ?? -1) })

    if let monitor = humanMonitor {
        let state = monitor.poll(targetWin: targetWin, windows: wins)
        // Abort ONLY if human explicitly clicked the game recently OR is currently holding a mouse button down mid-drag
        if abortHumanWithin > 0 && state.game_click_idle_seconds < abortHumanWithin {
            return ClickResponse(ok: false, aborted_human: true, occluded: false, mode: "aborted", x: x, y: y)
        }
        if !backgroundOnly && state.mouse_buttons_down != 0 {
            return ClickResponse(ok: false, aborted_human: true, occluded: false, mode: "button_busy", x: x, y: y)
        }
    }

    let src = CGEventSource(stateID: .privateState)
    let pt = CGPoint(x: x, y: y)
    let clampedHoldUs = useconds_t(max(20, min(120, holdMs)) * 1000)

    // Mode 1: Pure background process-direct delivery via `CGEvent.postToPid` (ZERO cursor movement, ZERO focus change!)
    if backgroundOnly, let targetPid = pid, targetPid > 0 {
        let p = pid_t(targetPid)
        if let mv = CGEvent(mouseEventSource: src, mouseType: .mouseMoved, mouseCursorPosition: pt, mouseButton: .left) {
            mv.postToPid(p)
        }
        usleep(6_000)
        let clicks = doubleClick ? 2 : 1
        for i in 1...clicks {
            if let down = CGEvent(mouseEventSource: src, mouseType: .leftMouseDown, mouseCursorPosition: pt, mouseButton: .left),
               let up = CGEvent(mouseEventSource: src, mouseType: .leftMouseUp, mouseCursorPosition: pt, mouseButton: .left) {
                down.setIntegerValueField(.mouseEventClickState, value: Int64(i))
                up.setIntegerValueField(.mouseEventClickState, value: Int64(i))
                down.postToPid(p)
                usleep(clampedHoldUs)
                up.postToPid(p)
            }
            if i < clicks {
                usleep(useconds_t(Int.random(in: 30_000...55_000)))
            }
        }
        return ClickResponse(ok: true, aborted_human: false, occluded: false, mode: "post_to_pid", x: x, y: y)
    }

    // Mode 2: Desktop HID click — verify the exact target pixel `(x, y)` is not covered by another window!
    if !activate && isPointOccludedByOtherWindow(x: x, y: y, targetWin: targetWin, windows: wins) {
        return ClickResponse(ok: false, aborted_human: false, occluded: true, mode: "point_occluded", x: x, y: y)
    }

    let savedCursor = CGEvent(source: nil)?.location
    let previousFrontApp = NSWorkspace.shared.frontmostApplication
    humanMonitor?.markBotEventStart()

    let alreadyFront = (wins.first(where: { $0.width >= 200 && $0.height >= 150 })?.pid == (pid ?? -1))
    var didTemporarilyActivate = false
    if activate, !alreadyFront, let targetPid = pid, targetPid > 0 {
        if let app = NSRunningApplication(processIdentifier: pid_t(targetPid)) {
            app.activate()
            didTemporarilyActivate = true
            usleep(22_000)
        }
    }

    var savedInsideTarget = false
    if let saved = savedCursor, let tw = targetWin {
        savedInsideTarget = (
            saved.x >= tw.x && saved.x <= (tw.x + tw.width) &&
            saved.y >= tw.y && saved.y <= (tw.y + tw.height)
        )
    }

    let startPt = savedCursor ?? pt
    let dx = pt.x - startPt.x
    let dy = pt.y - startPt.y
    let dist = hypot(dx, dy)
    // If borrowing cursor briefly while user works outside the game window, keep click snappy & restore instantly;
    // when cursor is resting inside the game window, use full curved Bezier trajectory!
    let steps = savedInsideTarget ? max(1, min(8, dist < 6.0 ? 1 : moveSteps)) : 1
    if steps > 1 {
        let arcSign: Double = Bool.random() ? 1.0 : -1.0
        let arcMag = min(14.0, max(2.5, dist * Double.random(in: 0.04...0.11))) * arcSign
        let nx = -dy / max(1.0, dist)
        let ny = dx / max(1.0, dist)
        let ctrl = CGPoint(
            x: 0.5 * (startPt.x + pt.x) + nx * arcMag,
            y: 0.5 * (startPt.y + pt.y) + ny * arcMag
        )
        for s in 1...steps {
            let u = Double(s) / Double(steps)
            let t = u * u * (3.0 - 2.0 * u)
            let omt = 1.0 - t
            let mx = omt * omt * startPt.x + 2.0 * omt * t * ctrl.x + t * t * pt.x
            let my = omt * omt * startPt.y + 2.0 * omt * t * ctrl.y + t * t * pt.y
            if let mv = CGEvent(mouseEventSource: src, mouseType: .mouseMoved, mouseCursorPosition: CGPoint(x: mx, y: my), mouseButton: .left) {
                mv.post(tap: .cghidEventTap)
            }
            usleep(useconds_t(Int.random(in: 4_500...8_500)))
        }
    } else {
        if let move = CGEvent(mouseEventSource: src, mouseType: .mouseMoved, mouseCursorPosition: pt, mouseButton: .left) {
            move.post(tap: .cghidEventTap)
        }
        usleep(7_000)
    }

    let clicks = doubleClick ? 2 : 1
    for i in 1...clicks {
        if let down = CGEvent(mouseEventSource: src, mouseType: .leftMouseDown, mouseCursorPosition: pt, mouseButton: .left),
           let up = CGEvent(mouseEventSource: src, mouseType: .leftMouseUp, mouseCursorPosition: pt, mouseButton: .left) {
            down.setIntegerValueField(.mouseEventClickState, value: Int64(i))
            up.setIntegerValueField(.mouseEventClickState, value: Int64(i))
            down.post(tap: .cghidEventTap)
            usleep(clampedHoldUs)
            up.post(tap: .cghidEventTap)
        }
        if i < clicks {
            usleep(useconds_t(Int.random(in: 30_000...55_000)))
        }
    }

    var finalCursor = pt
    if restoreCursor, let saved = savedCursor, !savedInsideTarget {
        if hypot(saved.x - pt.x, saved.y - pt.y) > 8.0 {
            usleep(6_000)
            if let back = CGEvent(mouseEventSource: src, mouseType: .mouseMoved, mouseCursorPosition: saved, mouseButton: .left) {
                back.post(tap: .cghidEventTap)
                finalCursor = saved
            }
        }
        // If we had to briefly activate the game while user was focused on another app outside, hand focus right back!
        if didTemporarilyActivate, let prevApp = previousFrontApp, prevApp.processIdentifier != pid_t(pid ?? -1) {
            prevApp.activate()
        }
    }

    humanMonitor?.markBotEventEnd(expectedCursor: finalCursor)
    return ClickResponse(ok: true, aborted_human: false, occluded: false, mode: "hid", x: x, y: y)
}

func runPersistentServer() {
    let humanMonitor = HumanActivityMonitor()
    var scCache: AnyObject? = nil
    if #available(macOS 14.0, *) {
        scCache = FastScreenCaptureCache()
    }
    let decoder = JSONDecoder()
    let defaultShmPath = "/tmp/easycard_fast_\(ProcessInfo.processInfo.processIdentifier).jpg"

    while let line = readLine(strippingNewline: true) {
        if line.isEmpty { continue }
        guard let data = line.data(using: .utf8),
              let req = try? decoder.decode(RpcCommand.self, from: data) else {
            printJSONLine(["ok": false])
            continue
        }

        switch req.cmd {
        case "ping":
            printJSONLine(["ok": true])
        case "permissions":
            printJSONLine(checkPermissions(prompt: req.prompt ?? false))
        case "list_windows":
            printJSONLine(listWindowsCG())
        case "human_state":
            let wins = listWindowsCG()
            let win = findWindow(windowId: req.window_id, query: req.query, windows: wins)
            printJSONLine(humanMonitor.poll(targetWin: win, windows: wins))
        case "capture", "capture_and_ocr":
            let outPath = req.out ?? defaultShmPath
            let withOcr = (req.cmd == "capture_and_ocr") ? (req.with_ocr ?? true) : (req.with_ocr ?? false)
            let res = captureWindowCombined(
                windowId: req.window_id,
                query: req.query,
                outPath: outPath,
                maxWidth: req.max_width ?? 1360,
                withOCR: withOcr,
                fastOCR: req.fast_ocr ?? false,
                format: req.format ?? "jpeg",
                scCache: scCache,
                humanMonitor: humanMonitor
            )
            printJSONLine(res)
        case "ocr":
            if let imgPath = req.image {
                printJSONLine(runOCR(imagePath: imgPath, fast: req.fast_ocr ?? false))
            } else {
                printJSONLine([OcrItem]())
            }
        case "click":
            let res = performClick(
                x: req.x ?? 0,
                y: req.y ?? 0,
                windowId: req.window_id,
                pid: req.pid,
                activate: req.activate ?? false,
                doubleClick: req.double_click ?? false,
                restoreCursor: req.restore_cursor ?? true,
                abortHumanWithin: req.abort_human_within ?? 0.45,
                holdMs: req.hold_ms ?? Int.random(in: 34...68),
                moveSteps: req.move_steps ?? 3,
                backgroundOnly: req.background_only ?? false,
                humanMonitor: humanMonitor
            )
            printJSONLine(res)
        case "quit":
            try? FileManager.default.removeItem(atPath: defaultShmPath)
            exit(0)
        default:
            printJSONLine(["ok": false])
        }
    }
    try? FileManager.default.removeItem(atPath: defaultShmPath)
}

let args = CommandLine.arguments
guard args.count >= 2 else {
    fputs("Usage: macos_bridge <serve|permissions|list-windows|capture|ocr|click> [options]\n", stderr)
    exit(1)
}

func argValue(_ flag: String) -> String? {
    if let idx = args.firstIndex(of: flag), idx + 1 < args.count {
        return args[idx + 1]
    }
    return nil
}

switch args[1] {
case "serve":
    runPersistentServer()
case "permissions":
    let prompt = args.contains("--prompt")
    printJSONLine(checkPermissions(prompt: prompt))
case "list-windows":
    printJSONLine(listWindowsCG())
case "capture":
    let wid = argValue("--window-id").flatMap { Int($0) }
    let query = argValue("--query")
    let out = argValue("--out") ?? "/tmp/easycard_frame.png"
    let maxW = argValue("--max-width").flatMap { Int($0) } ?? 1360
    let fmt = out.lowercased().hasSuffix(".jpg") ? "jpeg" : "png"
    printJSONLine(captureWindowCombined(windowId: wid, query: query, outPath: out, maxWidth: maxW, withOCR: args.contains("--ocr"), format: fmt))
case "ocr":
    guard let img = argValue("--image") else {
        fputs("Missing --image\n", stderr)
        exit(1)
    }
    printJSONLine(runOCR(imagePath: img, fast: args.contains("--fast")))
case "click":
    guard let xs = argValue("--x"), let x = Double(xs),
          let ys = argValue("--y"), let y = Double(ys) else {
        fputs("Missing --x / --y\n", stderr)
        exit(1)
    }
    let pid = argValue("--pid").flatMap { Int($0) }
    let wid = argValue("--window-id").flatMap { Int($0) }
    let dbl = args.contains("--double")
    let bg = args.contains("--background")
    let res = performClick(
        x: x,
        y: y,
        windowId: wid,
        pid: pid,
        activate: !bg && (pid != nil),
        doubleClick: dbl,
        restoreCursor: !args.contains("--no-restore"),
        abortHumanWithin: 0.0,
        backgroundOnly: bg,
        humanMonitor: nil
    )
    printJSONLine(res)
default:
    fputs("Unknown command: \(args[1])\n", stderr)
    exit(1)
}
