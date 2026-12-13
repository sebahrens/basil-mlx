// Per-block gated order-free sampling. The forward callback supplies the
// logits reduction and carries the selected latent between verifier calls.
public typealias Forward = @convention(c) (
    UnsafePointer<Int32>, UnsafePointer<Float>, Int32, Int32,
    UnsafeMutablePointer<Int32>, UnsafeMutablePointer<Float>, UnsafeMutablePointer<Float>
) -> Int32

@_cdecl("basil_swift_decode_block")
public func decodeBlock(
    _ tokens: UnsafeMutablePointer<Int32>,
    _ blockSize: Int32, _ start: Int32, _ end: Int32, _ stop: Int32,
    _ maxNodes: Int32, _ kMin: Int32, _ kMax: Int32, _ maxFree: Int32,
    _ tauOF: Double, _ maxGap: Double, _ tauDraft: Double,
    _ gammaFree: Double, _ tauFree: Double, _ earlyStop: Int32,
    _ alphas: UnsafePointer<Float>, _ stats: UnsafeMutablePointer<Int32>,
    _ forward: Forward
) -> Int32 {
    let size = Int(blockSize)
    let valid = Int(start)..<Int(end)
    let nodesLimit = min(Int(maxNodes), valid.count)
    let draftLimit = min(Int(kMax), nodesLimit - 1)
    let freeLimit = Int(maxFree)
    var frozen = Array(repeating: false, count: size)
    var nodes = Array(repeating: Int32(0), count: nodesLimit * size)
    var nodeAlphas = Array(repeating: Float(0), count: nodesLimit)
    var drawn = Array(repeating: Int32(0), count: nodes.count)
    var scores = Array(repeating: Float(0), count: nodes.count)
    var entropy = Array(repeating: Float(0), count: nodes.count)
    var passes: Int32 = 0
    var iterations: Int32 = 0
    var freeCommits: Int32 = 0
    var draftCount: Int32 = 0
    var treeNodes: Int32 = 0
    var committed = 0
    var selectedRow = 0

    func predict(_ rows: Int, previousRow: Int32) -> Bool {
        passes += 1
        return forward(nodes, nodeAlphas, Int32(rows), previousRow, &drawn, &scores, &entropy) == 0
    }

    func commit(_ position: Int, _ token: Int32) {
        tokens[position] = token
        frozen[position] = true
        committed += 1
    }

    func hasStopPrefix() -> Bool {
        guard earlyStop != 0 else { return false }
        for position in valid {
            if !frozen[position] { return false }
            if tokens[position] == stop { return true }
        }
        return false
    }

    for position in 0..<size { nodes[position] = tokens[position] }
    nodeAlphas[0] = alphas[0]
    guard predict(1, previousRow: -1) else { return -1 }

    while committed < valid.count {
        let rowOffset = selectedRow * size
        // Same stable confidence order as Torch's descending sort.
        let candidates = valid.filter { !frozen[$0] }.sorted {
            let lhs = scores[rowOffset + $0]
            let rhs = scores[rowOffset + $1]
            return lhs == rhs ? $0 < $1 : lhs > rhs
        }
        let entropies = candidates.map { Double(entropy[rowOffset + $0]) }
        var free = 1
        if tauFree > 0 && gammaFree > 0 && entropies[0] <= tauFree {
            var sum = entropies[0]
            var maximum = entropies[0]
            while free < min(candidates.count, freeLimit) {
                let value = entropies[free]
                let nextSum = sum + value
                let nextMax = max(maximum, value)
                guard value <= tauFree && nextSum - nextMax <= gammaFree else { break }
                sum = nextSum
                maximum = nextMax
                free += 1
            }
        }
        for position in candidates.prefix(free) { commit(position, drawn[rowOffset + position]) }
        freeCommits += Int32(free - 1)
        iterations += 1
        if committed == valid.count || hasStopPrefix() { break }

        let remaining = valid.count - committed
        var draft = min(draftLimit, remaining)
        if tauDraft > 0 && kMin < kMax {
            let lowEntropy = entropies.dropFirst(free).prefix(draft).prefix { $0 <= tauDraft }.count
            draft = min(draft, max(Int(kMin), lowEntropy + 1))
        }

        let draftPositions = candidates.dropFirst(free).prefix(draft)
        let draftTokens = draftPositions.map { drawn[rowOffset + $0] }
        let rows = draft + (remaining > draft ? 1 : 0)
        for position in 0..<size { nodes[position] = tokens[position] }
        nodeAlphas[0] = alphas[min(committed, size - 1)]
        for row in 1..<rows {
            let offset = row * size
            for position in 0..<size { nodes[offset + position] = nodes[offset - size + position] }
            nodes[offset + draftPositions[free + row - 1]] = draftTokens[row - 1]
            nodeAlphas[row] = alphas[min(committed + row, size - 1)]
        }

        draftCount += Int32(draft)
        treeNodes += Int32(rows)
        guard predict(rows, previousRow: Int32(selectedRow)) else { return -1 }

        // The first rejected draft row, or the leaf after all accepted drafts,
        // becomes the input to the next iteration.
        selectedRow = 0
        for (row, position) in draftPositions.enumerated() {
            let offset = row * size
            let verifierScore = scores[offset + position]
            let best = valid.lazy.filter { !frozen[$0] }.max {
                let lhs = scores[offset + $0]
                let rhs = scores[offset + $1]
                return lhs == rhs ? $0 > $1 : lhs < rhs
            }!
            let accepted = drawn[offset + position] == draftTokens[row]
                && (position == best || (
                    Double(entropy[offset + position]) <= tauOF
                    && Double(scores[offset + best]) - Double(verifierScore) <= maxGap
                ))
            guard accepted else { break }
            commit(position, draftTokens[row])
            selectedRow += 1
        }
        if hasStopPrefix() { break }
    }

    stats[0] = passes
    stats[1] = iterations
    stats[2] = Int32(committed)
    stats[3] = freeCommits
    stats[4] = draftCount
    stats[5] = treeNodes
    return 0
}
