import Foundation

/// Exact boundary of the union of foreground pixel cells, at half-pixel coordinates.
/// Four-connected diagonal contacts remain separate loops. Holes use even-odd/XOR fill.
public enum MaskContours {
    private struct Vertex: Hashable { let x: Int; let y: Int }
    private struct Edge { let from: Vertex; let to: Vertex; let direction: Int }
    public static func extract(_ mask: Tensor) throws -> [[[Double]]] {
        guard mask.rank == 2, mask.values.allSatisfy({ $0 == 0 || $0 == 1 }) else {
            throw TSError.invalid("Contours require a binary 2D mask")
        }
        let rows = mask.shape[0], columns = mask.shape[1]
        func foreground(_ y: Int, _ x: Int) -> Bool {
            y >= 0 && y < rows && x >= 0 && x < columns && mask.values[y*columns+x] != 0
        }
        var edges = [Edge](), outgoing = [Vertex:[Int]]()
        func edge(_ x1: Int, _ y1: Int, _ x2: Int, _ y2: Int, _ direction: Int) {
            let item = Edge(from:Vertex(x:x1,y:y1),to:Vertex(x:x2,y:y2),direction:direction)
            outgoing[item.from,default:[]].append(edges.count); edges.append(item)
        }
        for y in 0..<rows { for x in 0..<columns where foreground(y,x) {
            let l = 2*x-1, r = 2*x+1, t = 2*y-1, b = 2*y+1
            if !foreground(y-1,x) { edge(l,t,r,t,0) }
            if !foreground(y,x+1) { edge(r,t,r,b,1) }
            if !foreground(y+1,x) { edge(r,b,l,b,2) }
            if !foreground(y,x-1) { edge(l,b,l,t,3) }
        } }
        var used = [Bool](repeating:false,count:edges.count), loops = [[[Double]]]()
        for start in edges.indices where !used[start] {
            var current = start, polygon = [Vertex](), directions = [Int]()
            repeat {
                guard !used[current] else { throw TSError.invalid("Nonmanifold contour graph") }
                used[current] = true; let e = edges[current]
                polygon.append(e.from); directions.append(e.direction)
                if e.to == edges[start].from { break }
                let candidates = (outgoing[e.to] ?? []).filter { !used[$0] }
                // Right turn first separates diagonally touching components, preserving holes.
                let preference = [1,0,3,2]
                guard let next = candidates.min(by:{
                    preference.firstIndex(of:(edges[$0].direction-e.direction+4)%4)! < preference.firstIndex(of:(edges[$1].direction-e.direction+4)%4)!
                }) else { throw TSError.invalid("Open contour in binary pixel boundary") }
                current = next
            } while polygon.count <= edges.count
            guard polygon.count >= 4 else { throw TSError.invalid("Degenerate pixel contour") }
            // Keep direction changes; collinear vertices carry no geometric information.
            let corners = polygon.indices.filter { directions[($0+polygon.count-1)%polygon.count] != directions[$0] }
            loops.append(corners.map { [Double(polygon[$0].x)/2,Double(polygon[$0].y)/2] })
        }
        return loops
    }
    public static func patientPoints(_ polygon: [[Double]], plane: ViewerPlane) -> [[Double]] {
        polygon.map { p in (0..<3).map { plane.origin[$0] + plane.rowCosine[$0]*p[0]*plane.columnSpacing + plane.columnCosine[$0]*p[1]*plane.rowSpacing } }
    }
}
