// Batch OCR with Apple's Vision framework (on-device, no network).
//   swiftc -O tools/ocr.swift -o tools/ocr
//   printf '%s\t%s\n' a.png 1.0 b.png 0.6 | tools/ocr [--fast] [--top 0.75]
// Reads image paths from stdin, prints one JSON object per line: {"path": ..., "text": ...}.
// --top F keeps only text in the top fraction F of the image (the first screen of a page).
import Foundation
import Vision
import AppKit

var fast = false
var topFrac: Double = 1.0
var args = CommandLine.arguments.dropFirst()
while let a = args.first {
    args = args.dropFirst()
    if a == "--fast" { fast = true }
    else if a == "--top", let v = args.first, let d = Double(v) { topFrac = d; args = args.dropFirst() }
}

func ocr(_ path: String, _ frac: Double) -> String {
    guard let img = NSImage(contentsOfFile: path),
          let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { return "" }
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = fast ? .fast : .accurate
    req.usesLanguageCorrection = false
    req.recognitionLanguages = ["en-US", "fr-FR", "de-DE", "pt-BR", "es-ES", "it-IT", "nl-NL"]
    let f = min(frac, topFrac)
    if f < 1.0 {   // Vision's region of interest uses a bottom-left origin
        req.regionOfInterest = CGRect(x: 0, y: 1.0 - f, width: 1, height: f)
    }
    let h = VNImageRequestHandler(cgImage: cg, options: [:])
    do { try h.perform([req]) } catch { return "" }
    let obs = (req.results ?? []).sorted { $0.boundingBox.minY > $1.boundingBox.minY }
    return obs.compactMap { $0.topCandidates(1).first?.string }.joined(separator: " \n")
}

// each input line: path, or path<TAB>fraction-of-height-to-read
var paths: [String] = []
var fracs: [Double] = []
while let line = readLine() {
    let parts = line.split(separator: "\t", omittingEmptySubsequences: false).map(String.init)
    let p = parts[0].trimmingCharacters(in: .whitespaces)
    if p.isEmpty { continue }
    paths.append(p)
    fracs.append(parts.count > 1 ? (Double(parts[1]) ?? 1.0) : 1.0)
}
var results = [String](repeating: "", count: paths.count)
DispatchQueue.concurrentPerform(iterations: paths.count) { i in
    autoreleasepool { results[i] = ocr(paths[i], fracs[i]) }
}
for (p, t) in zip(paths, results) {
    let obj: [String: String] = ["path": p, "text": t]
    if let d = try? JSONSerialization.data(withJSONObject: obj), let s = String(data: d, encoding: .utf8) { print(s) }
}
