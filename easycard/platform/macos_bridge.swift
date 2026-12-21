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
    // Normalized [x1, y1, x2, y2] in top-left image coordinates (0..1)
    let bbox: [Double]
}

struct CaptureResult: Codable {
    let ok: Bool
    let backend: String
    let window: WindowRecord?
    let image_path: String
    let pixel_width: Int
    let pixel_height: Int
    let error: String?
}

struct PermissionStatus: Codable {
    let screen_capture: Bool
    let accessibility: Bool
}

func printJSON<T: Encodable>(_ value: T) {
    let encoder = JSONEncoder()
    if let data = try? encoder.encode(value),
       let text = String(data: data, encoding: .utf8) {
        print(text)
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

func findWindow(windowId: Int?, query: String?) -> WindowRecord? {
    let windows = listWindowsCG()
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

func saveCGImage(_ cgImage: CGImage, to outPath: String) -> Bool {
    let url = URL(fileURLWithPath: outPath) as CFURL
    guard let dest = CGImageDestinationCreateWithURL(url, UTType.png.identifier as CFString, 1, nil) else {
        return false
    }
    CGImageDestinationAddImage(dest, cgImage, nil)
    return CGImageDestinationFinalize(dest)
}

@available(macOS 14.0, *)
func captureViaScreenCaptureKit(win: WindowRecord, outPath: String) -> CaptureResult? {
    let sem = DispatchSemaphore(value: 0)
    var capturedImage: CGImage?
    var scError: String?

    Task {
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            guard let scWin = content.windows.first(where: { Int($0.windowID) == win.id }) else {
                scError = "SCWindow not found for windowID \(win.id)"
                sem.signal()
                return
            }
            let filter = SCContentFilter(desktopIndependentWindow: scWin)
            let config = SCStreamConfiguration()
            let scale = Double(filter.pointPixelScale)
            config.width = max(1, Int(Double(scWin.frame.width) * scale))
            config.height = max(1, Int(Double(scWin.frame.height) * scale))
            config.showsCursor = false
            config.ignoreShadowsSingleWindow = true
            let img = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
            capturedImage = img
        } catch {
            scError = "\(error)"
        }
        sem.signal()
    }

    _ = sem.wait(timeout: .now() + 3.0)
    if let img = capturedImage, saveCGImage(img, to: outPath) {
        return CaptureResult(
            ok: true,
            backend: "ScreenCaptureKit",
            window: win,
            image_path: outPath,
            pixel_width: img.width,
            pixel_height: img.height,
            error: nil
        )
    }
    _ = scError
    return nil
}

func captureWindow(windowId: Int?, query: String?, outPath: String) -> CaptureResult {
    guard let win = findWindow(windowId: windowId, query: query) else {
        return CaptureResult(
            ok: false,
            backend: "none",
            window: nil,
            image_path: outPath,
            pixel_width: 0,
            pixel_height: 0,
            error: "Window not found. Check Screen Recording permission or window query."
        )
    }

    if #available(macOS 14.0, *) {
        if let scResult = captureViaScreenCaptureKit(win: win, outPath: outPath) {
            return scResult
        }
    }

    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
    proc.arguments = ["-x", "-o", "-l", String(win.id), outPath]
    do {
        try proc.run()
        proc.waitUntilExit()
    } catch {
        return CaptureResult(ok: false, backend: "screencapture", window: win, image_path: outPath, pixel_width: 0, pixel_height: 0, error: "Failed to invoke screencapture: \(error)")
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
            error: "Capture failed (status \(proc.terminationStatus)). Grant Screen Recording permission to Terminal/IDE."
        )
    }

    return CaptureResult(
        ok: true,
        backend: "screencapture",
        window: win,
        image_path: outPath,
        pixel_width: cgImg.width,
        pixel_height: cgImg.height,
        error: nil
    )
}

func runOCR(imagePath: String) -> [OcrItem] {
    let url = URL(fileURLWithPath: imagePath)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cgImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        return []
    }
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
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["zh-Hans", "en-US"]
    request.usesLanguageCorrection = false

    let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
    try? handler.perform([request])
    return items
}

func clickPoint(x: Double, y: Double, pid: Int?, doubleClick: Bool) {
    if let targetPid = pid, targetPid > 0 {
        if let app = NSRunningApplication(processIdentifier: pid_t(targetPid)) {
            app.activate()
            usleep(35_000)
        }
    }
    let pt = CGPoint(x: x, y: y)
    if let move = CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: pt, mouseButton: .left) {
        move.post(tap: .cghidEventTap)
    }
    usleep(20_000)
    let clicks = doubleClick ? 2 : 1
    for i in 1...clicks {
        if let down = CGEvent(mouseEventSource: nil, mouseType: .leftMouseDown, mouseCursorPosition: pt, mouseButton: .left),
           let up = CGEvent(mouseEventSource: nil, mouseType: .leftMouseUp, mouseCursorPosition: pt, mouseButton: .left) {
            down.setIntegerValueField(.mouseEventClickState, value: Int64(i))
            up.setIntegerValueField(.mouseEventClickState, value: Int64(i))
            down.post(tap: .cghidEventTap)
            usleep(30_000)
            up.post(tap: .cghidEventTap)
        }
        if i < clicks {
            usleep(35_000)
        }
    }
}

let args = CommandLine.arguments
guard args.count >= 2 else {
    fputs("Usage: macos_bridge <permissions|list-windows|capture|ocr|click> [options]\n", stderr)
    exit(1)
}

func argValue(_ flag: String) -> String? {
    if let idx = args.firstIndex(of: flag), idx + 1 < args.count {
        return args[idx + 1]
    }
    return nil
}

switch args[1] {
case "permissions":
    let prompt = args.contains("--prompt")
    printJSON(checkPermissions(prompt: prompt))
case "list-windows":
    printJSON(listWindowsCG())
case "capture":
    let wid = argValue("--window-id").flatMap { Int($0) }
    let query = argValue("--query")
    let out = argValue("--out") ?? "/tmp/easycard_frame.png"
    printJSON(captureWindow(windowId: wid, query: query, outPath: out))
case "ocr":
    guard let img = argValue("--image") else {
        fputs("Missing --image\n", stderr)
        exit(1)
    }
    printJSON(runOCR(imagePath: img))
case "click":
    guard let xs = argValue("--x"), let x = Double(xs),
          let ys = argValue("--y"), let y = Double(ys) else {
        fputs("Missing --x / --y\n", stderr)
        exit(1)
    }
    let pid = argValue("--pid").flatMap { Int($0) }
    let dbl = args.contains("--double")
    clickPoint(x: x, y: y, pid: pid, doubleClick: dbl)
    print("{\"ok\":true}")
default:
    fputs("Unknown command: \(args[1])\n", stderr)
    exit(1)
}
